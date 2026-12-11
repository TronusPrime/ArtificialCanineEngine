import math

import pytest

from ace.contracts import EntityPercept, Emotions, GoalCandidate, Moment, Needs, ThingBelief, Traits
from ace.core.features import features
from ace.core.scorer import Scorer, candidates


def pup(**kw) -> Traits:
    t = dict(trainability=0.5, excitability=0.5, attachment=0.5, energy=0.5, boldness=0.5, impulsivity=0.5)
    t.update(kw)
    return Traits(**t)


def feel(seeking=0.1, fear=0.1, frustration=0.1, panic=0.1, play=0.1, mood=0.0) -> Emotions:
    return Emotions(seeking, fear, frustration, panic, play, mood)


def thing(eid, category, d, bearing=0.0, fam=0.0) -> EntityPercept:
    return EntityPercept(eid, category, attributes=(), place="desk", distance_m=d, bearing_rad=bearing,
                         approach_mps=0.0, size_m=0.0, salience=1.0, confidence=1.0, familiarity=fam)


def moment(emotions, things=(), harms=None, feelings=None, needs=None, q=None) -> Moment:
    harms = harms or {}
    return Moment(
        emotions=emotions,
        needs=needs or Needs(1.0, 0.5, 0.3, 0.4),
        things=tuple(things),
        owner=None,
        beliefs={t.entity_id: ThingBelief(harms.get(t.entity_id, 0.5), 0.5, 1.0, 1.0) for t in things},
        feelings=feelings or {},
        q=q or {},
    )


def sig(z):
    return 1 / (1 + math.exp(-z))


def test_explore_terms_match_hand_arithmetic():
    # explore: base 0.8 · seeking high(.30) 2 · bored high(.40) 1.5 · fear low(.45) 1.5, W = 5
    # average pup, so no centre moves. q = 0.5 on explore, sat = 0.5.
    m = moment(feel(seeking=0.5, fear=0.1), needs=Needs(1.0, 0.5, 0.3, 0.6), q={"explore": 0.5})
    sg = Scorer().score(GoalCandidate("explore", None), m, pup(), sat=0.5)

    m_seek = sig((0.5 - 0.30) / 0.08)           # σ(2.5)
    m_bored = sig((0.6 - 0.40) / 0.08)          # σ(2.5)
    m_fear = 1 - sig((0.1 - 0.45) / 0.08)       # 1 − σ(−4.375)

    assert sg.terms["base"] == pytest.approx(math.log(0.8))
    assert sg.terms["emo"] == pytest.approx(2 / 5 * math.log(m_seek) + 1.5 / 5 * math.log(m_fear))
    assert sg.terms["need"] == pytest.approx(1.5 / 5 * math.log(m_bored))
    assert sg.terms["context"] == 0.0
    assert sg.terms["belief"] == 0.0
    assert sg.terms["learned"] == pytest.approx(1.5 * (0.5 + 0.5) * 0.5)
    assert sg.terms["sat"] == pytest.approx(math.log(1 - 0.5 * 0.5))
    assert "component" not in sg.terms

    numeric = sum(v for v in sg.terms.values() if isinstance(v, float))
    assert numeric == pytest.approx(math.log(sg.score), abs=1e-9)
    assert sg.pers == pytest.approx(0.0, abs=1e-12)        # average pup: nothing from personality


def test_retreat_never_falls_as_harm_rises():
    vac = thing("vacuum_1", "vacuum", 1.0)
    retreat = GoalCandidate("retreat_from", "vacuum_1")
    scores = []
    for i in range(21):
        h = i / 20
        m = moment(feel(fear=0.6), things=[vac], harms={"vacuum_1": h})
        scores.append(Scorer().score(retreat, m, pup()).score)
    for lo, hi in zip(scores, scores[1:]):
        assert hi >= lo
    assert scores[-1] > scores[0]


def test_shy_pup_does_not_check_beside_the_vacuum():
    # toy 0.3 m past the vacuum, feeling 0.7 → good 0.85; play 0.5 → want_near 0.425
    vac = thing("vacuum_1", "vacuum", 1.0)
    toy = thing("toy_1", "toy", 1.3, fam=1.0)
    m = moment(feel(play=0.5), things=[vac, toy], harms={"vacuum_1": 0.45, "toy_1": 0.0},
               feelings={"toy_1": 0.7})

    bold = features(m, "vacuum_1", pup(boldness=0.9))
    shy = features(m, "vacuum_1", pup(boldness=0.1))

    assert bold["want_near"] == pytest.approx(0.425)
    # bold: loss_weight 0.6 → 4 · (min(0.55 · 0.425, 0.45 · 0.6) − 0.5 · 0.45 · 0.6) = 0.395
    assert bold["check"] == pytest.approx(0.395)
    # shy: loss_weight 1.4 → 4 · (0.23375 − 0.315) < 0 → clipped to 0
    assert shy["check"] == 0.0


def test_unknown_distance_scores_without_blowing_up():
    # V1 sends distance inf ("? m") when it can't size a thing. Every option should still score.
    cup = thing("cup_1", "cup", math.inf, fam=0.2)
    ball = thing("sports_ball_1", "sports ball", 0.6)
    m = moment(feel(seeking=0.4), things=[cup, ball], feelings={"sports_ball_1": 0.7})

    f = features(m, "cup_1", pup())
    assert f["close"] == 0.0
    assert f["want_near"] == 0.0                # distance to the ball is unknown, so it isn't "beside"

    ranked = Scorer().rank(candidates(m), m, pup())
    assert len(ranked) == len(candidates(m))
    for sg in ranked:
        assert math.isfinite(sg.score) and sg.score > 0
        assert math.isfinite(sg.pers)
