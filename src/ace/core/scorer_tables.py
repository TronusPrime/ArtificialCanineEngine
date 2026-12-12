from dataclasses import dataclass, field


@dataclass(frozen=True)
class Cond:
    feature: str | tuple[str, ...]      # "fear", or ("frustration", "panic") for max(frustration, panic)
    kind: str                           # "high", "low" or "near"
    c0: float                           # starting centre, before personality
    weight: float
    width: float | None = None          # None = the default for its kind (0.08 high/low, 0.15 near)
    shifts: dict[str, float] = field(default_factory=dict)    # trait -> k


@dataclass(frozen=True)
class Component:
    name: str | None                    # "alarm", "soothing"... or None for one-component goals
    base: float
    conds: tuple[Cond, ...]


PROFILES: dict[str, tuple[Component, ...]] = {
    "retreat_from": (
        Component(None, 0.9, (
            Cond("fear", "high", 0.55, 3, shifts={"boldness": 0.30}),
            Cond("harm", "high", 0.45, 2),
            Cond("threat_near", "high", 0.40, 1),
        )),
    ),
    "bark_at": (
        Component("alarm", 0.6, (
            Cond("fear", "near", 0.45, 2, shifts={"boldness": 0.20}),
            Cond("harm", "high", 0.40, 1.5),
            Cond("activation", "high", 0.40, 1, shifts={"excitability": -0.20}),
        )),
        Component("frustrated", 0.6, (
            Cond("frustration", "high", 0.50, 2),
            Cond("activation", "high", 0.50, 1, shifts={"excitability": -0.20}),
            Cond("good", "high", 0.50, 1),
        )),
    ),
    "investigate": (
        Component(None, 0.8, (
            Cond("seeking", "high", 0.30, 2),
            Cond("fear", "low", 0.55, 2, shifts={"boldness": 0.30}),
            Cond(("check", "novelty"), "high", 0.40, 1.5),
        )),
    ),
    "look_to_owner": (
        Component(None, 0.5, (
            Cond("owner_here", "high", 0.5, 2),
            Cond("unsure_now", "near", 0.40, 1.5, width=0.2, shifts={"trainability": -0.10}),
        )),
    ),
    "go_to_owner": (
        Component(None, 0.7, (
            Cond("owner_here", "high", 0.5, 2),
            Cond("want_person", "high", 0.50, 2, shifts={"attachment": -0.30}),
        )),
    ),
    "follow_owner": (
        Component(None, 0.7, (
            Cond("owner_here", "high", 0.5, 2),
            Cond("leaving_owner", "high", 0.30, 2),
            Cond("want_person", "high", 0.40, 1, shifts={"attachment": -0.30}),
        )),
    ),
    "seek_attention": (
        Component(None, 0.6, (
            Cond("owner_near", "high", 0.50, 1),
            Cond(("social_need", "panic", "frustration"), "high", 0.50, 2, shifts={"attachment": -0.20}),
            Cond("fear", "low", 0.50, 1),
        )),
    ),
    "wait_by_door": (
        Component(None, 0.8, (
            Cond("owner_here", "low", 0.5, 3),
            Cond("panic", "high", 0.30, 2, shifts={"attachment": -0.20}),
        )),
    ),
    "play_with": (
        Component(None, 1.0, (
            Cond("play", "high", 0.35, 2.5),
            Cond("fear", "low", 0.30, 2, shifts={"boldness": 0.20, "impulsivity": 0.10}),
            Cond("good", "high", 0.55, 1.5),
            Cond("play_need", "high", 0.30, 1),
            Cond("tired", "low", 0.75, 1, shifts={"energy": 0.20}),
        )),
    ),
    "chew": (
        Component("playful", 0.9, (
            Cond("play", "high", 0.30, 2),
            Cond("fear", "low", 0.50, 1.5, shifts={"boldness": 0.20}),
            Cond("good", "high", 0.50, 1),
            Cond("activation", "low", 0.80, 0.5),
        )),
        Component("soothing", 0.7, (
            Cond(("frustration", "panic"), "high", 0.40, 2),
            Cond("fear", "low", 0.60, 1),
            Cond("good", "high", 0.40, 1),
        )),
    ),
    "steal": (
        Component(None, 0.6, (
            Cond("play", "high", 0.50, 2, shifts={"impulsivity": -0.30}),
            Cond("fear", "low", 0.25, 2),
            Cond("good", "high", 0.60, 1),
            Cond("owner_here", "high", 0.5, 0.5),
        )),
    ),
    "zoomies": (
        Component(None, 0.5, (
            Cond("play", "high", 0.60, 2),
            Cond("activation", "high", 0.60, 2, shifts={"impulsivity": -0.20, "excitability": -0.30}),
            Cond("fear", "low", 0.30, 1.5),
            Cond("tired", "low", 0.60, 1),
        )),
    ),
    "explore": (
        Component(None, 0.8, (
            Cond("seeking", "high", 0.30, 2),
            Cond("bored", "high", 0.40, 1.5, shifts={"energy": -0.20}),
            Cond("fear", "low", 0.45, 1.5, shifts={"boldness": 0.30}),
        )),
    ),
    "rest": (
        Component(None, 0.9, (
            Cond("tired", "high", 0.40, 2, shifts={"energy": 0.30}),
            Cond("activation", "low", 0.50, 2, shifts={"excitability": -0.20}),
        )),
    ),
    "recharge": (
        Component(None, 1.0, (
            Cond("tired", "high", 0.60, 3),
        )),
    ),
    "sit": (
        Component(None, 0.15, (
            Cond("activation", "low", 0.60, 1),
        )),
    ),
    "lie_down": (
        Component(None, 0.15, (
            Cond("activation", "low", 0.60, 1),
            Cond("tired", "high", 0.30, 0.5),
        )),
    ),
    "drop_item": (
        Component(None, 0.10, (
            Cond("activation", "low", 0.70, 1),
        )),
    ),
}

TOYLIKE = {"sports ball", "teddy bear", "frisbee", "toy", "sock", "shoe"}

TERM_GROUP: dict[str | tuple[str, ...], str] = {
    # emo
    "seeking": "emo", "fear": "emo", "frustration": "emo", "panic": "emo", "play": "emo",
    "happy": "emo", "activation": "emo", "unsure_now": "emo", ("frustration", "panic"): "emo",
    # need
    "tired": "need", "play_need": "need", "social_need": "need", "bored": "need", "want_person": "need",
    ("social_need", "panic", "frustration"): "need",
    # context
    "close": "context", "coming": "context", "leaving": "context", "threat_near": "context",
    "owner_here": "context", "owner_near": "context", "leaving_owner": "context", "novelty": "context",
    # belief
    "harm": "belief", "unsure": "belief", "check": "belief", ("check", "novelty"): "belief",
    # learned
    "good": "learned",
}
