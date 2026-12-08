from numpy import clip
import math

from ace.contracts import Needs
from ace.core.beliefs import Beliefs
from ace.core.emotions import EmotionCore, most_harmful


def close_from_distance(distance_m) -> float:
    return clip(1- distance_m / 5, 0, 1)

class LiveLoop:
    core: EmotionCore
    beliefs: Beliefs
    needs: Needs
    
    def __init__(self, core, beliefs, needs):
        self.core = core
        self.beliefs = beliefs
        self.needs = needs
        self.last_t = None
        self.seen_categories = set()
        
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

        for entity in entities:
            if entity.category not in self.seen_categories:
                self.seen_categories.add(entity.category)
                self.core.on_novel()
            
            close = close_from_distance(entity.distance_m)
            self.beliefs.observe(entity.entity_id, entity.category, close=close, dt_s=dt)
            
        harm, close = most_harmful([(self.beliefs.get(e.entity_id).harm, close_from_distance(e.distance_m)) for e in entities])
            
        self.core.step(dt, self.needs, harm=harm, close=close)
        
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
        
        return lines
                
            
