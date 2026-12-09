import json

SCHEMA_VERSION = 1

ENTITY_FIELDS = (
    "entity_id", "category", "bearing_rad", "elevation_rad",
    "distance_m", "size_m", "p_exists", "p_category", "p_identity",
    "status", "time_since_seen_s", "approach_mps",
    "bearing_sigma_rad", "distance_sigma_m", "age_s", "color_words",
)

FIELD_TYPES = {
    "entity_id":         ("str",   False),
    "category":          ("str",   False),
    "bearing_rad":       ("float", False),
    "elevation_rad":     ("float", False),
    "distance_m":        ("float", True),
    "size_m":            ("float", True),
    "p_exists":          ("float", False),
    "p_category":        ("float", False),
    "p_identity":        ("float", True),
    "status":            ("str",   False),
    "time_since_seen_s": ("float", False),
    "approach_mps":      ("float", False),
    "bearing_sigma_rad": ("float", True),
    "distance_sigma_m":  ("float", True),
    "age_s":             ("float", False),
    "color_words":       ("list",  False),
}

def encode_tick(seq, t_s, entities) -> str:
    return json.dumps({"v": SCHEMA_VERSION, "seq": seq, "t": t_s, "entities": entities})

def _is_number(x) -> bool:
    if isinstance(x, bool):
        return False
    return isinstance(x, (int, float))

def decode_tick(line) -> dict:
    results = []
    try:
        msg = json.loads(line)
    except json.JSONDecodeError:
        raise ValueError("[decode_tick]: bad JSON")
    
    if not isinstance(msg, dict):
        raise ValueError("[decode_tick]: msg is not dict")
    
    v = msg.get("v")
    if type(v) is not int or v != SCHEMA_VERSION:
        raise ValueError("[decode_tick]: v is not SCHEMA_VERSION")
    
    seq = msg.get("seq")
    if type(seq) is not int:
        raise ValueError("[decode_tick]: seq is not int")
    
    if not _is_number(msg.get("t")):
        raise ValueError("[decode_tick]: t is not number")
    
    entities = msg.get("entities")
    if type(entities) is not list:
        raise ValueError("[decode_tick]: entities is not list")
    
    for entity in entities:
        if not isinstance(entity, dict):
            raise ValueError("[decode_tick]: entity not dict")
        clean = {}
        for name in ENTITY_FIELDS:
            if name not in entity:
                raise ValueError("[decode_tick]: field missing from entity")
            if entity[name] is None:
                if not FIELD_TYPES[name][1]:
                    raise ValueError("[decode_tick]: Non-nullable field is None")
                clean[name] = None
                continue
            if FIELD_TYPES[name][0] == "float" and not _is_number(entity[name]):
                raise ValueError("[decode_tick]: float field is not float")
            if FIELD_TYPES[name][0] == "str" and not isinstance(entity[name], str):
                raise ValueError("[decode_tick]: str field is not str")
            if FIELD_TYPES[name][0] == "list" and not isinstance(entity[name], list):
                raise ValueError("[decode_tick]: list field is not list")
            clean[name] = entity[name]
        results.append(clean)
    return {"v": v, "seq": seq, "t": msg["t"], "entities": results}