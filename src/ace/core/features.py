import math

from numpy import clip

def thing_distance(a, b) -> float:
    if a.distance_m == math.inf or b.distance_m == math.inf:
        return math.inf
    xa = a.distance_m * math.cos(a.bearing_rad)
    xb = b.distance_m * math.cos(b.bearing_rad)
    ya = a.distance_m * math.sin(a.bearing_rad)
    yb = b.distance_m * math.sin(b.bearing_rad)
    
    return math.hypot((xa-xb), (ya-yb))

def check_value(harm, want_near, loss_weight) -> float:
    return clip(4 * (min((1 - harm) * want_near, harm * loss_weight) - 0.5 * harm * loss_weight), 0, 1)
    
def features(moment, target, traits) -> dict[str, float]:
    e = moment.emotions
    n = moment.needs
    owner = moment.owner
    
    if owner is None:
        owner_here, owner_near, leaving_owner = 0.0, 0.0, 0.0
    else:
        owner_here = 1.0
        owner_near = clip(1 - owner.distance_m / 3, 0, 1)
        speed = owner.approach_mps if owner.approach_mps is not None else 0.0
        leaving_owner = clip(-speed / 0.5, 0, 1)

    f = {
        "seeking": e.seeking,
        "fear": e.fear,
        "frustration": e.frustration,
        "panic": e.panic,
        "play": e.play,
        "happy": (e.mood + 1) / 2,
        "activation": max(e.seeking, e.fear, e.frustration, e.panic, e.play),
        "tired": 1 - n.battery,
        "play_need": n.play,
        "social_need": n.social,
        "bored": n.novelty,
        "owner_here": owner_here,
        "owner_near": owner_near,
        "leaving_owner": leaving_owner,
        "want_person": max(n.social, e.fear, e.panic),
        "unsure_now": max(e.fear, e.frustration),
        "loss_weight": 1 + (0.5 - traits.boldness)
    }

    if target is not None:
        x = None
        for thing in moment.things:
            if thing.entity_id == target:
                x = thing
        if x is None:
            raise ValueError(f"[features]: {target} is not perceived")

        speed = x.approach_mps if x.approach_mps is not None else 0.0
        f["close"] = clip(1 - x.distance_m / 5, 0, 1)
        f["coming"] = clip(speed / 0.5, 0, 1)
        f["leaving"] = clip(-speed / 0.5, 0, 1)
        f["threat_near"] = max(f["close"], f["coming"])

        b = moment.beliefs[target]
        f["harm"] = b.harm
        f["unsure"] = b.unsure
        f["good"] = (moment.feelings.get(target, 0.0) + 1) / 2

        best = 0.0
        for y in moment.things:
            if y.entity_id == target:
                continue
            if thing_distance(x, y) <= 1.5:
                good = (moment.feelings.get(y.entity_id, 0.0) + 1) / 2 * e.play
                best = max(good, best)

        f["want_near"] = best

        f["check"] = check_value(f["harm"], f["want_near"], f["loss_weight"])
        f["novelty"] = 1 - x.familiarity

    return f