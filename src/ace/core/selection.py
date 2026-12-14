from ace.contracts import Emotions, ScoredGoal, Switch
import numpy as np
import math

TAU = 2.0

def temperature(impulsivity, activation) -> float:
    return 0.05 + 0.45*impulsivity + 0.2*max(0, activation - 0.5)
    
def activation(e: Emotions) -> float:
    return max(e.seeking, e.fear, e.frustration, e.panic, e.play)

def threshold(impulsivity) -> float:
    return 0.10 + 0.3*(1 - impulsivity)

def sigma(T) -> float:
    return 0.15*T

class Selector:
    def __init__(self, rng):
        self.rng = rng
        self.current = None
        self.accumulators = {}
        self.pending = False
        self.rival = None
        self.satiation = {}
        self.hold = (0.0)
        
    def step(self, ranked, traits, activation, dt_s) -> Switch | None:
        self.hold = max(0.0, self.hold - dt_s)
        offered = {it.candidate.option_id for it in ranked}
        
        if self.current:
            cur_id = self.current.option_id
        else:
            cur_id = None
            
        if cur_id in offered:
            self.satiation.setdefault(cur_id, 0.0)
        for oid in self.satiation:
            if cur_id == oid and cur_id in offered:
                self.satiation[oid] = min(1.0, self.satiation[oid] + dt_s / 120)
            else:
                self.satiation[oid] *= 0.5 ** (dt_s / 60)
    

        for oid in list(self.accumulators):
            if oid not in offered:
                self.accumulators.pop(oid)
            
        s = sigma(temperature(traits.impulsivity, activation))
        ids = sorted(offered)
        eps = self.rng.standard_normal(len(ids))
        noise = dict(zip(ids, eps))
        spread = s * math.sqrt(TAU / 2 * (1 - math.exp(-2 * dt_s / TAU)))
        
        for item in ranked:
            oid = item.candidate.option_id
            target = math.log(item.score)
            
            old = self.accumulators.get(oid, target)
            self.accumulators[oid] = target + (old - target)*math.exp(-dt_s / TAU) + spread * noise[oid]

        if not ranked:
            return None
        if self.pending:
            return None
        if self.current is None:
            best = max(ranked, key=lambda it: self.accumulators[it.candidate.option_id])
            self.pending = True
            self.rival = best.candidate
            return Switch(best.candidate,  self._shortlist(ranked, best))
        else:
            if self.current.option_id not in offered:
                best = max(ranked, key=lambda it: self.accumulators[it.candidate.option_id])
                self.pending = True
                self.rival = best.candidate
                return Switch(best.candidate,  self._shortlist(ranked, best))
            cur_a = self.accumulators[self.current.option_id]
            
            rival = max(
                (it for it in ranked if it.candidate.option_id != self.current.option_id),
                key=lambda it: self.accumulators[it.candidate.option_id],
                default=None,
            )
            if rival is None:
                return None
            theta = threshold(traits.impulsivity)
            
            if self.hold > 1e-9:
                return None
            if self.accumulators[rival.candidate.option_id] - cur_a >= theta:
                self.pending = True
                self.rival = rival.candidate
                return Switch(rival.candidate,  self._shortlist(ranked, rival))
        return None
    
    def _shortlist(self, ranked, rival) -> tuple[ScoredGoal, ...]:
        a = lambda it: self.accumulators[it.candidate.option_id]
        best = max(ranked, key=lambda it: self.accumulators[it.candidate.option_id])
        picks = [rival]
        extras = []
        for item in ranked:
            if self.current is not None:
                if item.candidate.option_id == self.current.option_id:
                    picks.append(item)
            
            cutoff = a(best) - math.log(2)
            
            if a(item) >= cutoff and item not in picks:
                extras.append(item)
        extra_picks = sorted(extras, key=a, reverse=True)[:2]
        picks+=extra_picks
        return tuple(sorted(picks, key=a, reverse=True)[:4])
    
    def commit(self, choice):
        if self.current and self.rival and self.rival != choice:
                self.hold = 10.0
        if choice is not None:
            self.current = choice
        self.pending = False
        self.rival = None