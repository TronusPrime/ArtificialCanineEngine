from ace.contracts import EntityPercept
import math

ENTITY_FIELDS = (
    "entity_id", "category", "bearing_rad", "elevation_rad",
    "distance_m", "size_m", "p_exists", "p_category", "p_identity",
    "status", "time_since_seen_s", "approach_mps",
    "bearing_sigma_rad", "distance_sigma_m", "age_s", "color_words",
)

def entities_from_wire(msg, place) -> tuple[EntityPercept, ...]:
    entities = msg["entities"]
    percepts = []
    for e in entities:
        distance_m = e.get("distance_m")
        size_m = e.get("size_m")
        attributes = ()
        salience = e.get("p_exists")
        confidence = e.get("p_exists") * e.get("p_category")
        familiarity = 0.0
        color_words = tuple(e.get("color_words"))
        
        if distance_m is None:
            distance_m = math.inf
        if size_m is None:
            size_m = 0.0
        
        percepts.append(EntityPercept(
            e.get("entity_id"),
            e.get("category"),
            attributes=attributes,
            place=place,
            distance_m=distance_m,
            bearing_rad=e.get("bearing_rad"),
            approach_mps=e.get("approach_mps"),
            size_m=size_m,
            salience=salience,
            confidence=confidence,
            familiarity=familiarity,
            elevation_rad=e.get("elevation_rad"),
            p_exists=e.get("p_exists"),
            p_identity=e.get("p_identity"),
            p_category=e.get("p_category"),
            status=e.get("status"),
            time_since_seen_s=e.get("time_since_seen_s"),
            bearing_sigma_rad=e.get("bearing_sigma_rad"),
            distance_sigma_m=e.get("distance_sigma_m"),
            age_s=e.get("age_s"),
            color_words=color_words
            ))
    return tuple(percepts)
        
        