
from dataclasses import dataclass
from typing import Mapping

# Traits- What is the puppy like?
@dataclass(frozen=True, slots=True)
class Traits:
    trainability: float
    excitability: float
    attachment: float
    energy: float
    boldness: float
    impulsivity: float
    
# ThingBelief- beliefs about a thing
@dataclass(frozen=True, slots=True)
class ThingBelief:
    harm: float
    unsure: float
    alpha: float
    beta: float

# Needs- What a puppy needs
@dataclass(frozen=True, slots=True)
class Needs:
    battery: float
    play: float
    social: float
    novelty: float

# Emotions- What a puppy feels now
@dataclass(frozen=True, slots=True)
class Emotions:
    seeking: float
    fear: float
    frustration: float
    panic: float
    play: float
    mood: float

# Emotional Tendencies- how sensitive is a pup to certain emotions
@dataclass(frozen=True, slots=True)
class EmotionalTendencies:
    seeking: float
    fear: float
    frustration: float
    panic: float
    play: float
    mood: float
    calm_down: float

# Tone- how a person said something.
@dataclass(frozen=True, slots=True)
class Tone:
    valence: float
    arousal: float
    stern: float

# Entity Percept- what ACE sees/ Computer Vision Feed
@dataclass(frozen=True, slots=True)
class EntityPercept:
    entity_id: str 
    category: str
    attributes: tuple[str, ...] 
    place: str
    distance_m: float 
    bearing_rad: float 
    approach_mps: float
    size_m: float
    salience: float 
    confidence: float 
    familiarity: float
    elevation_rad: float = 0.0
    p_exists: float = 1.0
    p_identity: float | None = None
    p_category: float = 1.0
    status: str = "visible"
    time_since_seen_s: float = 0.0
    bearing_sigma_rad: float | None = None
    distance_sigma_m: float | None = None
    age_s: float = 0.0
    color_words: tuple[str, ...] = ()


GOAL_TARGETS: dict[str, bool] = {
    "play_with": True, 
    "go_to_owner": False, 
    "follow_owner": False, 
    "explore": False, 
    "investigate": True, 
    "rest": False, 
    "recharge": False, 
    "seek_attention": False, 
    "retreat_from": True, 
    "sit": False, 
    "lie_down": False, 
    "drop_item": False, 
    "steal": True, 
    "chew": True, 
    "zoomies": False, 
    "bark_at": True, 
    "look_to_owner": False, 
    "wait_by_door": False
    }


@dataclass(frozen=True, slots=True)
class GoalCandidate:
    goal: str
    target: str | None
    
    @property
    def option_id(self) -> str:
        if self.target is None:
            return self.goal
        return f"{self.goal}:{self.target}"
    
    def __post_init__(self):
        if self.goal not in GOAL_TARGETS:
            raise ValueError("[GoalCandidate]: goal not in GOAL_TARGETS")
        if self.target and not GOAL_TARGETS[self.goal]:
            raise ValueError("[GoalCandidate]: target on a goal that takes none")
        if not self.target and GOAL_TARGETS[self.goal]:
            raise ValueError("[GoalCandidate]: no target on a goal that takes one")
        
@dataclass(frozen=True, slots=True)
class Moment:
    emotions: Emotions
    needs: Needs
    things: tuple[EntityPercept, ...]
    owner: EntityPercept | None
    beliefs: Mapping[str, ThingBelief]
    feelings: Mapping[str, float]
    q: Mapping[str, float]
    
    
    def __post_init__(self):
        for thing in self.things:
            if thing.entity_id not in self.beliefs:
                raise ValueError(f"[Moment]: no belief for {thing.entity_id}")
        for feeling, num in self.feelings.items():
            if num < -1.0 or num > 1.0:
                raise ValueError(f"[Moment]: feeling {feeling} is out of bounds")
        if self.owner is not None:
            for thing in self.things:
                if thing.entity_id == self.owner.entity_id:
                    raise ValueError("[Moment]: owner is in things")
                
@dataclass(frozen=True, slots=True)
class ScoredGoal:
    candidate: GoalCandidate
    score: float
    terms: Mapping[str, float | str]
    pers: float
    
@dataclass(frozen=True, slots=True)
class Switch:
    rival: GoalCandidate
    shortlist: tuple[ScoredGoal, ...]

@dataclass(frozen=True, slots=True)
class ReviewContext:
    shortlist: tuple[ScoredGoal, ...]
    current: GoalCandidate | None
    labels: Mapping[str, str]
    situation_text: str
    personality_text: str
    memories: tuple[str, ...]
    heard_text: str
    recent_thoughts: tuple[str, ...]

@dataclass(frozen=True, slots=True)
class Decision:
    choice: GoalCandidate | None
    thought: str
    source: str
    shortlist: tuple[ScoredGoal, ...]
    latency_ms: float
