
from dataclasses import dataclass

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
