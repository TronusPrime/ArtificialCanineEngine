"""My own live-loop tests."""
import json
import threading
import time
from pathlib import Path

from ace.contracts import Decision, EmotionalTendencies, EntityPercept, Needs, Traits
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore
from ace.live.loop import LiveLoop

PRIOR_PATH = Path(__file__).parent.parent / "data/derived/emotion_prior.json"
_PRIOR = json.loads(PRIOR_PATH.read_text())
BANDS = tuple((b["up_to_level"], b["multiplier"]) for b in _PRIOR["speeds"]["calm_down_bands"])
CALM = Needs(battery=1.0, play=0.0, social=0.0, novelty=0.0)


def test_fear_of_a_close_new_thing_peaks_early_then_fades():
    # A new shoe sits 0.5 m away and does nothing for 20 minutes, one tick per second.
    # Fear should peak in the first few minutes, then habituation brings it back down.
    core = EmotionCore(EmotionalTendencies(*[0.5] * 7), BANDS)
    loop = LiveLoop(core, Beliefs(), CALM)
    shoe = EntityPercept("shoe_1", "shoe", (), "desk", 0.5, 0.0, 0.0, 0.1, 0.9, 0.81, 0.0)

    fear = []
    for t in range(20 * 60):
        loop.step((shoe,), float(t))
        fear.append(core.state.fear)

    peak_at = fear.index(max(fear))
    assert peak_at < 5 * 60                 # peaks within the first five minutes
    assert fear[-1] < max(fear)             # and ends lower than its peak


class HangsOnThoughts:
    """Stands in for Reviewer: switch calls answer at once with the rival; thought calls hang until released."""

    def __init__(self):
        self.release = threading.Event()
        self.calls = []

    def decide(self, ctx, seed):
        self.calls.append(ctx)
        thought_call = len(ctx.shortlist) == 1 and ctx.shortlist[0].candidate == ctx.current
        if thought_call:
            self.release.wait(5.0)
        first = ctx.shortlist[0].candidate
        return Decision(choice=None if first == ctx.current else first, thought="hmm", source="llm",
                        shortlist=ctx.shortlist, latency_ms=1.0)


def _wait_for(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.001)
    return cond()


def test_switch_behind_a_hung_thought_falls_back():
    # A thought call that never returns must not freeze the dog: a switch queued behind it gets 1.5 s,
    # then takes the fallback.
    ball = EntityPercept("sports_ball_1", "sports ball", (), "desk", 0.6, 0.1, 0.0, 0.0, 1.0, 1.0, 0.0)
    cup = EntityPercept("cup_1", "cup", (), "desk", 0.8, -0.2, 0.0, 0.0, 1.0, 1.0, 0.0)
    rev = HangsOnThoughts()
    core = EmotionCore(EmotionalTendencies(*[0.5] * 7), BANDS)
    calm = Traits(0.5, 0.5, 0.5, 0.5, 0.5, 0.0)
    loop = LiveLoop(core, Beliefs(), Needs(1.0, 0.5, 0.3, 0.4), traits=calm, reviewer=rev)
    try:
        loop.step((ball,), 0.0)
        loop.in_flight.result(timeout=2.0)                 # the first pick answers at once
        t = 0.1
        while True:                                        # step until the thought call goes out, ~10 s later
            loop.step((ball,), t)
            t = round(t + 0.1, 1)
            if loop.in_flight is not None:
                break
            assert t < 15, "no thought call within 15 s"
        assert _wait_for(lambda: len(rev.calls) == 2)
        assert len(rev.calls[1].shortlist) == 1            # it is a thought call, and it hangs
        assert loop.selector.current.target == "sports_ball_1"

        loop.step((cup,), t)                               # the ball leaves while the thought hangs
        assert loop.selector.pending
        lines = []
        for k in range(1, 17):                             # 1.6 s later, still hung
            lines += loop.step((cup,), round(t + 0.1 * k, 1))
        wants = [l for l in lines if l.startswith("want")]
        assert len(wants) == 1 and wants[0].endswith("(fallback)"), lines
        assert not loop.selector.pending and loop.selector.current.target == "cup_1"
    finally:
        rev.release.set()
