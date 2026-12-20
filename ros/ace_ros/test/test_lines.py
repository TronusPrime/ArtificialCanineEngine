"""Tests for turning the loop's text lines into messages."""
from pytest import approx

from ace_ros.lines import parse_line


def test_see_line_has_no_message():
    # The loop prints one of these for every thing in view; they are for people, not for a topic.
    assert parse_line("see sports_ball_1 0.12 m 7° right") == []
    assert parse_line("see person_1 ? m 23° left") == []


def test_feel_line_with_three_emotions():
    feelings = parse_line("feel seeking 0.50→0.70  fear 0.20→0.15  play 0.00→0.25")
    assert [f.emotion for f in feelings] == ["seeking", "fear", "play"]
    assert [f.before for f in feelings] == approx([0.50, 0.20, 0.00])
    assert [f.after for f in feelings] == approx([0.70, 0.15, 0.25])


def test_thought_keeps_words_that_look_like_other_lines():
    [thought] = parse_line("think want that ball (now), feel brave")
    assert thought.text == "want that ball (now), feel brave"


def test_want_for_a_thing_with_a_long_name():
    [want] = parse_line("want investigate:dining_table_1 0.77 (fallback)")
    assert (want.goal, want.target, want.source) == ("investigate", "dining_table_1", "fallback")
    assert want.score == approx(0.77)
