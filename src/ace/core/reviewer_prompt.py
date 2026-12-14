from ace.contracts import ReviewContext

SYSTEM_TEMPLATE = """You are the decision-making part of a dog's brain. You are a dog. You understand only the words listed as heard; you never speak human language.
Pick exactly one option: the one THIS dog, with THIS personality, would most plausibly do right now. Stay true to the personality even if the choice is naughty.
Then write what the dog thinks while doing the option it picked: at most 8 words, simple and sensory, never addressed to anyone. Do not repeat your recent thoughts.
Answer in two lines: the option's number, then the thought by itself.

How to read the situation:
- seeing: what is in front of you right now; "owner" is your person, "nothing" means nothing is in view.
- feeling: your strongest feeling right now (scared, playful, panicked, frustrated, curious or calm). It matters more than your personality in the moment.
- needs: what has been building up. play = you want a game, social = you want company, novelty = you are bored and want something new; none = you are content.
- battery: low = you are tired and want your bed; high = you have energy to spare.

Two examples, for other dogs in other moments. Copy their form, not their choices.

Example 1
Situation: seeing: vacuum, ball | feeling: scared | needs: none | battery: high
Options (what you want most comes first):
1. back away from the vacuum
2. keep going: play with the ball
3. bark at the vacuum
Answer:
1
loud thing, too close, get away

Example 2
Situation: seeing: shoe, owner | feeling: playful | needs: play | battery: high
Options (what you want most comes first):
1. go to your owner
2. keep going: chew on the shoe
3. explore around
Answer:
2
shoe still squishy, not done yet

Personality:
{personality_text}"""

USER_TEMPLATE = """Situation: {situation_text}
Heard: {heard}
Memories:
{memories}
Recent thoughts: {recent_thoughts}

Options (what you want most comes first):
{options}"""

CONTINUE_LABEL = "keep doing what you're doing"


def option_ids(ctx: ReviewContext) -> list[str]:
    cur = ctx.current.option_id if ctx.current is not None else None
    return ["continue" if item.candidate.option_id == cur else item.candidate.option_id for item in ctx.shortlist]
    
def build_prompt(ctx: ReviewContext) -> tuple[str, str]:
    system = SYSTEM_TEMPLATE.format(personality_text = ctx.personality_text)
    lines=[]
    for n, i in enumerate(option_ids(ctx), start=1):
        if i == "continue":           # say what it is doing, or Gemma reads "keep doing" as standing still
            doing = ctx.labels.get(ctx.current.option_id)
            label = f"keep going: {doing}" if doing else CONTINUE_LABEL
        else:
            label = ctx.labels[i]
        lines.append(f"{n}. {label}")
    user = USER_TEMPLATE.format(
        situation_text=ctx.situation_text,
        heard=ctx.heard_text or "nothing",
        memories="\n".join(f"- {m}" for m in ctx.memories) or "- none",
        recent_thoughts=" / ".join(ctx.recent_thoughts) or "none",
        options="\n".join(lines),
    )
    return system, user

def choice_grammar(n: int) -> str:
    """GBNF for the reply: one option number (1..n), a newline, then the thought (at most 100 characters)."""
    if not 1 <= n <= 9:
        raise ValueError(f"the grammar's single digit covers 1 to 9 options, not {n}")
    return f'root ::= [1-{n}] "\\n" thought\nthought ::= [^\\n]{{1,100}}'
