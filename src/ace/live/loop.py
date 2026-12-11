from numpy import clip
import math
import dataclasses

from ace.contracts import Moment, Needs, Traits
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore, most_harmful
from ace.core.features import features
from ace.core.scorer import Scorer, candidates

DEFAULT_FEELINGS = {"sports ball": 0.7, "cup": 0.0, "person": 0.3}
AVG = Traits(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)

def close_from_distance(distance_m) -> float:
    return clip(1- distance_m / 5, 0, 1)

class LiveLoop:
    core: EmotionCore
    beliefs: Beliefs
    needs: Needs
    
    def __init__(self, core, beliefs, needs, traits=AVG, feelings=DEFAULT_FEELINGS):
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
            ranked = self.scorer.rank(candidates(now_moment), now_moment, traits=self.traits)
            top = ranked[0]
            if top.candidate.option_id != self.last_want:
                lines.append(f"want {top.candidate.option_id} {top.score:.2f}")
                self.last_want = top.candidate.option_id
        
        return lines
                
            


