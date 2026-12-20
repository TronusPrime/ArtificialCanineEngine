import os

import pytest

# A domain of its own, so these tests never hear a robot that happens to be running.
os.environ["ROS_DOMAIN_ID"] = "88"


@pytest.fixture
def ros():
    import rclpy
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def make_tick():
    """Returns a function that builds one tick holding one ball per (bearing, distance) pair."""
    def make(seq, *balls):
        entities = []
        for i, (bearing, distance) in enumerate(balls):
            entities.append({
                "entity_id": f"sports_ball_{i + 1}", "category": "sports ball",
                "bearing_rad": bearing, "elevation_rad": 0.0, "distance_m": distance,
                "size_m": 0.057, "p_exists": 0.9, "p_category": 0.9, "p_identity": None,
                "status": "visible", "time_since_seen_s": 0.0, "approach_mps": 0.0,
                "bearing_sigma_rad": None, "distance_sigma_m": None, "age_s": 0.05,
                "color_words": ["yellow"],
            })
        return {"v": 1, "seq": seq, "t": 0.1 * seq, "entities": entities}
    return make
