import dataclasses

import numpy as np
import math
from ace.contracts import GoalCandidate, ScoredGoal, Traits
from ace.core.features import features
from ace.core.scorer_tables import PROFILES, TERM_GROUP, TOYLIKE

DEFAULT_WIDTH = {"high": 0.08, "low": 0.08, "near": 0.15}

def sigmoid(z) -> float:
    if -z <= 0:
        return 1 / (1 + np.exp(-z))
    else:
        return np.exp(z) / (1 + np.exp(z))


def high(f, c, w=0.08):
    if w <= 0:
        raise ValueError("[high]: w <= 0")
    return sigmoid((f - c) / w)


def low(f, c, w=0.08):
    if w <= 0:
        raise ValueError("[low]: w <= 0")
    return 1 - sigmoid((f - c) / w)


def near(f, c, w=0.15):
    if w <= 0:
        raise ValueError("[near]: w <= 0")
    return np.exp(-0.5 * ((f - c) / w) ** 2)

def center(c0, shifts, traits) -> float:
    res = 0
    fields = dataclasses.fields(Traits)
    names = [field.name for field in fields]
    for name, k in shifts.items():
        if name not in names:
            raise ValueError("[center]: invalid trait")
        res += k * (getattr(traits, name) - 0.5)
    return c0 + res

def geo_mean(values, weights, floor=0.01) -> float:
    if len(values) != len(weights):
        raise ValueError("[geo_mean]: mismatch lengths between values and weights")
    w_sum = 0
    res = 1
    for i in range(len(weights)):
        if weights[i] <= 0:
            raise ValueError(f"[geo_mean]: invalid weight {weights[i]}")
        w_sum += weights[i]
    for i in range(len(values)):
        res *= max(values[i], floor) ** (weights[i] / w_sum)
    return res

def candidates(moment) -> list[GoalCandidate]:
    cands = []
    for thing in moment.things:
        tid = thing.entity_id
        cands.append(GoalCandidate("investigate", tid))
        cands.append(GoalCandidate("retreat_from", tid))
        cands.append(GoalCandidate("bark_at", tid))
        if thing.category in TOYLIKE:
            cands.append(GoalCandidate("play_with", tid))
            cands.append(GoalCandidate("chew", tid))
            cands.append(GoalCandidate("steal", tid))
    if moment.owner is not None:
        cands.append(GoalCandidate("go_to_owner", None))
        cands.append(GoalCandidate("follow_owner", None))
        cands.append(GoalCandidate("seek_attention", None))
        cands.append(GoalCandidate("look_to_owner", None))
    else:
        cands.append(GoalCandidate("wait_by_door", None))
    for goal in ("explore", "rest", "recharge", "sit", "lie_down", "zoomies"):
        cands.append(GoalCandidate(goal, None))
    return cands

class Scorer:
    def _cond(self, c, f, traits) -> float:
        
        if isinstance(c.feature, tuple):
            value = max(f[name] for name in c.feature)
        else:
            value = f[c.feature]
        centre = center(c.c0, c.shifts, traits)
        width = c.width if c.width is not None else DEFAULT_WIDTH[c.kind]
        if c.kind == "high":
            return high(value, centre, width)
        if c.kind == "near":
            return near(value, centre, width)
        if c.kind == "low":
            return low(value, centre, width)

    def _value(self, goal, f, traits):
        best, best_comp = -1.0, None
        for comp in PROFILES[goal]:
            ms = [self._cond(c, f, traits) for c in comp.conds]
            ws = [c.weight for c in comp.conds]
            v = comp.base * geo_mean(ms, ws)
            if v > best:
                best, best_comp = v, comp
        return best, best_comp

    def score(self, candidate, moment, traits, sat=0.0) -> ScoredGoal:
        if not 0.0 <= sat <= 1.0:
            raise ValueError("[score]: sat is out of bounds")
        f = features(moment, candidate.target, traits)
        value, comp = self._value(candidate.goal, f, traits)
        q = moment.q.get(candidate.option_id, 0.0)
        score = value * np.exp(1.5 * (0.5 + traits.trainability) * q) * (1 - 0.5 * sat)
        
        return ScoredGoal(candidate, score, terms=self._terms(comp, f, traits, q, sat), pers=self._pers(candidate, moment, sat, score))

    def _terms(self, comp, f, traits, q, sat) -> dict:
        terms = {"base": math.log(comp.base), "emo": 0.0, "need": 0.0, "context": 0.0,
                 "belief": 0.0, "learned": 0.0, "sat": math.log(1 - 0.5 * sat)}
        W = sum(c.weight for c in comp.conds)
        for c in comp.conds:
            m = self._cond(c, f, traits)
            terms[TERM_GROUP[c.feature]] += (c.weight / W) * math.log(max(m, 0.01))
        terms["learned"] += 1.5 * (0.5 + traits.trainability) * q
        if comp.name is not None:
            terms["component"] = comp.name
        return terms
    
    def _pers(self, candidate, moment, sat, score) -> float:
        avg = Traits(0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
        f = features(moment, candidate.target, avg)
        value, _ = self._value(candidate.goal, f, avg)
        q = moment.q.get(candidate.option_id, 0.0)
        avg_score = value * math.exp(1.5 * (0.5 + avg.trainability) * q) * (1 - 0.5 * sat)
        return math.log(score) - math.log(avg_score)
    
    def rank(self, cands, moment, traits, sat=None) -> list[ScoredGoal]:
        sat = sat or {}
        results = [self.score(c, moment, traits, sat.get(c.option_id, 0.0)) for c in cands]
        return sorted(results, key=lambda s: (-s.score, s.candidate.option_id))