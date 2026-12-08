from ace_vision.percepts import Detection, entity_records


def test_ball_moving_left_to_right_gives_falling_bearings():
    # A ball sweeps across a 1920x1200 frame, one frame per x position.
    # Left of center is positive bearing, so the bearing should drop at every step.
    bearings = []
    for x in (100, 500, 960, 1400, 1820):
        det = Detection((x - 40, 560, x + 40, 640), 0.9, "sports ball")
        (rec,) = entity_records([det], (1920, 1200), 1000.0, {"sports ball": 0.065}, 0.0, 0.0)
        bearings.append(rec["bearing_rad"])

    assert bearings[0] > 0 > bearings[-1]                          # starts left, ends right
    assert all(a > b for a, b in zip(bearings, bearings[1:]))     # strictly falling
