from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import math
import dataclasses
from dataclasses import dataclass

from ace.contracts import Moment, Needs, Traits, ReviewContext
from ace.runtime.narrate import label, situation_text
from ace.core.personality_text import describe
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore, most_harmful
from ace.core.features import features
from ace.core.scorer import Scorer, candidates
from ace.core.selection import Selector, activation

DEFAULT_FEELINGS = {"sports ball": 0.7, "cup": 0.0, "person": 0.3}
AVG = Traits(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
STALE_S = 1.5             # a switch call with no answer by then is dropped
THOUGHT_EVERY_S = 10.0    # a thought after this long with no commit or answer

def close_from_distance(distance_m) -> float:
    return np.clip(1- distance_m / 5, 0, 1)

@dataclass(frozen=True, slots=True)
class LoopStatus:
    goal: str | None
    target: str | None
    score: float | None
    emotions: dict[str, float]
    ticks: int
    call_in_flight: bool

class LiveLoop:
    core: EmotionCore
    beliefs: Beliefs
    needs: Needs
    
    def __init__(self, core, beliefs, needs, traits=AVG, feelings=DEFAULT_FEELINGS, reviewer=None, seed=0):
        self.core = core
        self.beliefs = beliefs
        self.needs = needs
        self.last_t = None
        self.seen_categories = set()
        self.traits = traits
        self.feelings = feelings
        self.scorer = Scorer()
        self.seen_s = {}
        self.last_want = None
        self.selector = Selector(np.random.default_rng(seed))
        self.recent_thoughts = deque(maxlen=3)
        self.in_flight = None
        self.reviewer = reviewer
        self.seed = seed
        self.calls = 0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.call_kind = None
        self.call_rival = None
        self.call_started = 0.0
        self.call_stale = False
        self.last_quiet_s = 0.0
        self.waiting_switch = None
        self.waiting_since = 0.0
        self.tick_count = 0
        self.most_recent_ranked = []
        
    def familiarity(self, entity_id) -> float:
        return 1 - 0.5 ** (self.seen_s.get(entity_id, 0.0) / 60)
    
    def step(self, entities, now_s) -> list[str]:
        lines = []
        prev = self.core.state
        
        dt = -1.0
        if self.last_t is None:
            dt = 0.0
        else:
            dt = now_s - self.last_t
        if dt < 0.0: 
            raise ValueError("[step]: dt can't be negative")
        
        self.last_t = now_s
        self.tick_count+=1

        for e in entities:
            if e.entity_id in self.seen_s:
                self.seen_s[e.entity_id] += dt
            else:
                self.seen_s[e.entity_id] = 0.0          # first sighting starts at 0
        entities = [dataclasses.replace(e, familiarity=self.familiarity(e.entity_id)) for e in entities]



        for entity in entities:
            if entity.category not in self.seen_categories:
                self.seen_categories.add(entity.category)
                self.core.on_novel()
            
            close = close_from_distance(entity.distance_m)
            self.beliefs.observe(entity.entity_id, entity.category, close=close, dt_s=dt)
            
            
        moment = Moment(
            emotions=prev,
            needs=self.needs,
            things=tuple(entities),
            owner=None,
            beliefs={e.entity_id: self.beliefs.get(e.entity_id) for e in entities},
            feelings={e.entity_id: self.feelings.get(e.category, 0.0) for e in entities},
            q={},
        )
        
        interest = 0.0
        for e in entities:
            if self.seen_s[e.entity_id] < 5:
                continue
            f = features(moment, e.entity_id, self.traits)
            interest = max(interest, f["check"], f["novelty"])

        harm, close = most_harmful([(self.beliefs.get(e.entity_id).harm, close_from_distance(e.distance_m)) for e in entities])
            
        self.core.step(dt, self.needs, harm=harm, close=close, interest=interest)
        
        for e in entities:
            distance = None
            side = None
            
            if e.distance_m == math.inf:
                distance = "?"
            else:
                distance = f"{e.distance_m:.2f}"
            deg = round(abs(math.degrees(e.bearing_rad)))
            
            if deg == 0:
                side = "ahead"
            elif e.bearing_rad > 0:
                side = "left"
            else:
                side = "right"
            lines.append(f"see {e.entity_id} {distance} m {deg}° {side}")
        
        after = self.core.state
        items = []
        for name in ('seeking', 'fear', 'frustration', 'panic', 'play', 'mood'):
            prev_e = getattr(prev, name)
            next_e = getattr(after, name)
            
            if abs(next_e - prev_e) >= 0.01:
                    items.append(f"{name} {prev_e:.2f}→{next_e:.2f}")
        if items:
            lines.append("feel " + "  ".join(items))
            
        if entities:
            now_moment = dataclasses.replace(moment, emotions=after)
            ranked = self.scorer.rank(candidates(now_moment), now_moment, traits=self.traits, sat=self.selector.satiation)
            self.most_recent_ranked = ranked
            # 1. A call has finished: commit a switch's answer, print any thought.
            if self.in_flight is not None and self.in_flight.done():
                lines += self._read_call(ranked, now_s)

            # 2. A switch was waiting for the worker (it was busy with a thought): send it now.
            if self.waiting_switch is not None and self.in_flight is None:
                sw, self.waiting_switch = self.waiting_switch, None
                self._submit(sw.shortlist, now_moment, "switch", sw.rival, now_s)
            elif self.waiting_switch is not None and now_s - self.waiting_since >= STALE_S:
                sw, self.waiting_switch = self.waiting_switch, None    # the thought call hung: don't wait on it
                lines += self._commit(self._fallback(sw.rival, ranked), ranked, "fallback", now_s)

            # 3. A switch call with no answer after 1.5 s is stale: take the fallback, drop the answer later.
            if (self.in_flight is not None and self.call_kind == "switch" and not self.call_stale
                    and now_s - self.call_started >= STALE_S):
                self.call_stale = True
                lines += self._commit(self._fallback(self.call_rival, ranked), ranked, "fallback", now_s)

            # 4. The selector. A switch is committed at once, sent to Gemma, or queued behind a thought.
            sw = self.selector.step(ranked, self.traits, activation(after), dt)
            if sw is not None:
                if self.reviewer is None or self.call_stale:      # no Gemma, or Gemma is hung
                    lines += self._commit(self._fallback(sw.rival, ranked), ranked, "fallback", now_s)
                elif self.in_flight is None:
                    self._submit(sw.shortlist, now_moment, "switch", sw.rival, now_s)
                else:                                             # the worker is busy with a thought
                    self.waiting_switch, self.waiting_since = sw, now_s

            # 5. 10 s of the same thing and nothing in flight: ask for a thought about the current goal.
            if (self.reviewer is not None and self.in_flight is None and not self.selector.pending
                    and self.selector.current is not None
                    and now_s - self.last_quiet_s >= THOUGHT_EVERY_S):
                item = next((s for s in ranked if s.candidate == self.selector.current), None)
                if item is not None:
                    self._submit((item,), now_moment, "thought", None, now_s)
        else:
            self.selector.step([], self.traits, activation(after), dt)   # time out of view still counts
        return lines

    def _read_call(self, ranked, now_s) -> list[str]:
        """The call in flight has finished. A switch's answer is committed; a thought's choice is ignored.
        A stale call's answer is dropped entirely: its fallback was already committed."""
        fut, self.in_flight = self.in_flight, None
        if self.call_stale:
            self.call_stale = False
            return []
        try:
            d = fut.result()
        except Exception:                                  # anything the reviewer didn't catch
            d = None
        lines = []
        if self.call_kind == "switch":
            offered = {s.candidate for s in ranked}
            if d is None or (d.choice is not None and d.choice not in offered):
                lines += self._commit(self._fallback(self.call_rival, ranked), ranked, "fallback", now_s)
            else:
                lines += self._commit(d.choice, ranked, d.source, now_s)   # None = keep going
        if d is not None and d.thought:
            lines.append(f"think {d.thought}")
            self.recent_thoughts.append(d.thought)
        self.last_quiet_s = now_s
        return lines

    def _commit(self, choice, ranked, source, now_s) -> list[str]:
        """Commit a choice (None = keep the current goal). Returns the want line if the goal changed."""
        self.selector.commit(choice)
        self.last_quiet_s = now_s
        w = self._want_line(ranked, source)
        return [w] if w else []

    def _submit(self, shortlist, moment, kind, rival, now_s):
        """Hand a call to the worker thread. It is read on a later step."""
        self.in_flight = self.pool.submit(self.reviewer.decide, self._ctx(shortlist, moment), self.seed + self.calls)
        self.calls += 1
        self.call_kind, self.call_rival, self.call_started = kind, rival, now_s

    def _fallback(self, rival, ranked):
        if rival in {s.candidate for s in ranked}:
            return rival
        return ranked[0].candidate
    
    def _ctx(self, shortlist, moment):
        return ReviewContext(
        shortlist=shortlist,
            current=self.selector.current,
            labels={s.candidate.option_id: label(s.candidate, moment) for s in shortlist},
            situation_text=situation_text(moment),
            personality_text=describe(self.traits),
            memories=(), heard_text="",
            recent_thoughts=tuple(self.recent_thoughts))
    
    def _want_line(self, ranked, source):
        cur = self.selector.current
        if cur is None or cur.option_id == self.last_want:
            return None
        else:
            for item in ranked:
                if item.candidate.option_id == cur.option_id:
                    score = item.score
                    want = f"want {cur.option_id} {score:.2f} ({source})"
                    self.last_want = cur.option_id
                    return want
                
    def status(self) -> LoopStatus:
        cur = self.selector.current
        goal, target, score = None, None, None
        if cur is not None:
            goal, target = cur.goal, cur.target
            for item in self.most_recent_ranked:
                if item.candidate.option_id == cur.option_id:
                    score = item.score
        emotions = dataclasses.asdict(self.core.state)
        ticks = self.tick_count
        call_in_flight = self.in_flight is not None
        return LoopStatus(goal=goal, target=target, score=score, emotions=emotions, ticks=ticks, call_in_flight=call_in_flight)