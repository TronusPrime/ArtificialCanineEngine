"""Q9: my own live-loop test, on something the autograder doesn't check."""
import json
from pathlib import Path

from ace.contracts import EmotionalTendencies, EntityPercept, Needs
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
