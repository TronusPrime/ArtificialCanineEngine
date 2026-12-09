"""brain side: read one JSON tick per line on stdin, step the live loop, print what it says.

    <vision process> | .venv/bin/python -m ace.live

The brain can't import ace_vision, so it doesn't use decode_tick. In V1 its own check is only the
version and that every field in ENTITY_FIELDS is present; it trusts the types (both ends are yours).
"""
import json
import sys
import time
from pathlib import Path

from ace.contracts import EmotionalTendencies, Needs
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore
from ace.live.loop import LiveLoop
from ace.live.wire_in import ENTITY_FIELDS, entities_from_wire

PRIOR_PATH = Path(__file__).resolve().parents[3] / "data" / "derived" / "emotion_prior.json"


def test_pup() -> LiveLoop:
    prior = json.loads(PRIOR_PATH.read_text())
    bands = tuple((b["up_to_level"], b["multiplier"]) for b in prior["speeds"]["calm_down_bands"])
    core = EmotionCore(EmotionalTendencies(*[0.5] * 7), bands)
    return LiveLoop(core, Beliefs(), Needs(1.0, 0.0, 0.0, 0.0))


def check(msg) -> None:
    if not isinstance(msg, dict) or msg.get("v") != 1 or isinstance(msg.get("v"), bool):
        raise ValueError("not a v1 tick")
    if not isinstance(msg.get("entities"), list):
        raise ValueError("no entities list")
    for e in msg["entities"]:
        missing = [f for f in ENTITY_FIELDS if f not in e]
        if missing:
            raise ValueError(f"entity missing {missing}")


def main():
    loop = test_pup()
    for line in sys.stdin:
        line = line.strip()          # Windows senders end lines with \r\n
        if not line:
            continue
        try:
            msg = json.loads(line)
            check(msg)
        except ValueError as e:
            print(f"[brain] skipped a bad line: {e}", file=sys.stderr, flush=True)
            continue
        for out in loop.step(entities_from_wire(msg, "desk"), time.monotonic()):
            print(out, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
