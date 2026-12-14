from ace.contracts import GoalCandidate, ReviewContext, ScoredGoal
from ace.core.reviewer import Reviewer
from ace.core.reviewer_prompt import build_prompt


class Canned:
    """Stands in for LlamaCppClient: every complete() returns the same text."""

    def __init__(self, text):
        self.text, self.calls = text, 0

    def complete(self, system, user, grammar, seed, timeout_s):
        self.calls += 1
        return self.text


def option(option_id, score) -> ScoredGoal:
    goal, _, target = option_id.partition(":")
    return ScoredGoal(GoalCandidate(goal, target or None), score, terms={}, pers=0.0)


def ctx(shortlist, current=None) -> ReviewContext:
    labels = {"play_with:ball_1": "play with the sports ball", "explore": "explore around",
              "chew:shoe_1": "chew on the shoe"}
    return ReviewContext(
        shortlist=tuple(shortlist),
        current=current,
        labels={s.candidate.option_id: labels[s.candidate.option_id] for s in shortlist},
        situation_text="seeing: sports ball, shoe | feeling: playful | needs: play | battery: high",
        personality_text="You are curious and happy to check out new things.",
        memories=(),
        heard_text="",
        recent_thoughts=(),
    )


def switch():
    """A switch: play with the ball is the rival, explore is what the dog is doing now."""
    return ctx([option("play_with:ball_1", 0.6), option("chew:shoe_1", 0.4), option("explore", 0.35)],
               current=GoalCandidate("explore", None))


def test_prompt_numbers_options_in_shortlist_order():
    system, user = build_prompt(switch())
    one = user.index("1. play with the sports ball")
    two = user.index("2. chew on the shoe")
    three = user.index("3. keep going: explore around")      # the current goal is offered as "keep going"
    assert one < two < three
    assert "curious" in system                                # personality goes in the system prompt
    assert "feeling: playful" in user and "Heard: nothing" in user


def test_choice_zero_is_off_menu():
    # The grammar only allows 1..n, but a server that ignores it could send 0; that must not pick option n.
    client = Canned("0\nhmm")
    d = Reviewer(client).decide(switch(), seed=0)
    assert d.source == "fallback" and d.thought == ""
    assert d.choice.option_id == "play_with:ball_1"                # a failed switch falls back to the rival
    assert client.calls == 1


def test_extra_lines_after_the_thought_are_dropped():
    # Only the first line after the number is the thought; anything after it would break the one-line output.
    d = Reviewer(Canned("1\nsniff sniff\nand another line")).decide(switch(), seed=0)
    assert d.source == "llm" and d.choice.option_id == "play_with:ball_1"
    assert d.thought == "sniff sniff"
