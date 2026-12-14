import math

import numpy as np
import pytest

from ace.contracts import GoalCandidate, ScoredGoal, Traits
from ace.core.selection import TAU, Selector, threshold


class NoNoise:
    """Stands in for numpy's Generator with every draw 0, so the accumulators move without noise."""

    def standard_normal(self, size=None):
        return np.zeros(size) if size is not None else 0.0


def pup(**kw) -> Traits:
    t = dict(trainability=0.5, excitability=0.5, attachment=0.5, energy=0.5, boldness=0.5, impulsivity=0.5)
    t.update(kw)
    return Traits(**t)


def option(option_id, score) -> ScoredGoal:
    goal, _, target = option_id.partition(":")
    return ScoredGoal(GoalCandidate(goal, target or None), score, terms={}, pers=0.0)


def picked(sel, ranked, traits):
    """First step with no current goal, then commit what it picked."""
    sw = sel.step(ranked, traits, 0.3, 0.0)
    assert sw is not None
    sel.commit(sw.rival)
    return sw.rival


def test_satiation_by_hand():
    # 30 s as the current goal: +30/120. Then 60 s while something else is current: halves.
    sel = Selector(NoNoise())
    picked(sel, [option("explore", 0.6), option("rest", 0.2)], pup())
    for _ in range(300):
        sel.step([option("explore", 0.6), option("rest", 0.2)], pup(), 0.3, 0.1)
    assert sel.satiation["explore"] == pytest.approx(0.25, abs=1e-9)

    sw = sel.step([option("explore", 0.05), option("rest", 0.9)], pup(), 0.3, 60.0)
    sel.commit(sw.rival)
    assert sel.current.option_id == "rest"
    assert sel.satiation["explore"] == pytest.approx(0.75, abs=1e-9)  # still current during that step: +60/120
    for _ in range(600):
        sel.step([option("explore", 0.05), option("rest", 0.9)], pup(), 0.3, 0.1)
    assert sel.satiation["explore"] == pytest.approx(0.375, abs=1e-6) # 60 s not current: halved


def test_shortlist_cut_at_half_the_best():
    # After a long gap every a equals ln(score), so "a >= a_best - ln 2" means "score >= best / 2".
    sel = Selector(NoNoise())
    picked(sel, [option("sit", 0.9)], pup())
    sw = sel.step([option("explore", 0.8), option("rest", 0.41), option("zoomies", 0.39), option("sit", 0.1)],
                  pup(), 0.3, 100.0)
    ids = [s.candidate.option_id for s in sw.shortlist]
    assert ids == ["explore", "rest", "sit"]          # 0.41 >= 0.4 is in, 0.39 is cut; the current goal always stays


def test_switch_on_the_tick_the_lead_passes_theta():
    # explore stays at 0.5. rest jumps from 0.2 to 0.9, and its accumulator rises toward ln 0.9 with time
    # constant TAU. Solve for the moment its lead over explore reaches theta; the switch comes on the first
    # tick at or after it, and not one tick before.
    traits = pup()
    th = threshold(traits.impulsivity)
    lo, hi, cur = math.log(0.2), math.log(0.9), math.log(0.5)
    t_star = -TAU * math.log((hi - cur - th) / (hi - lo))
    first_tick = math.ceil(t_star / 0.1 - 1e-9)

    sel = Selector(NoNoise())
    picked(sel, [option("explore", 0.5), option("rest", 0.2)], traits)
    for k in range(1, first_tick + 5):
        sw = sel.step([option("explore", 0.5), option("rest", 0.9)], traits, 0.3, 0.1)
        if k < first_tick:
            assert sw is None, f"switched at tick {k}, before the lead reached theta"
        else:
            assert sw is not None and sw.rival.option_id == "rest" and k == first_tick
            break
