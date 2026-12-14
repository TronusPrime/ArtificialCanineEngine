import re
import time

from ace.contracts import Decision, ReviewContext
from ace.core.reviewer_prompt import build_prompt, choice_grammar, option_ids

# Gemma sometimes starts the thought with a label copied from the instructions ("Thought bubble: ...").
# Stripped here so it never reaches the screen or the recent thoughts it reads next time.
THOUGHT_LABEL = re.compile(r"^\s*(thought bubble|thought)\s*:\s*", re.IGNORECASE)

class Reviewer:
    def __init__(self, client, timeout_s=1.5):
        self.client = client
        self.timeout_s = timeout_s

    def decide(self, ctx: ReviewContext, seed) -> Decision:
        if not ctx.shortlist:
            return Decision(choice=None, thought="", source="fallback", shortlist=(), latency_ms=0.0)

        ids = option_ids(ctx)
        system, user = build_prompt(ctx)

        start = time.perf_counter()

        try:
            text = self.client.complete(system, user, choice_grammar(len(ids)), seed, timeout_s=self.timeout_s)
            first, _, thought = text.partition("\n")
            thought = thought.partition("\n")[0]
            n = int(first)                      # "two" → ValueError → fallback
            if not 1 <= n <= len(ids):
                raise ValueError(f"off-menu number: {n}")
            thought = THOUGHT_LABEL.sub("", thought).strip()
            if not thought:
                raise ValueError("no thought")
            picked = ids[n - 1]
        except (TimeoutError, ConnectionError, ValueError, KeyError, TypeError):
            latency_ms = (time.perf_counter() - start) * 1000
            first = ctx.shortlist[0].candidate
            choice = None if first == ctx.current else first
            return Decision(choice=choice, thought="", source="fallback",
                            shortlist=ctx.shortlist, latency_ms=latency_ms)
        latency_ms = (time.perf_counter() - start) * 1000

        if picked == "continue":
            choice = None
        else:
            by_id = {s.candidate.option_id: s.candidate for s in ctx.shortlist}
            choice = by_id[picked]
        return Decision(choice=choice, thought=thought, source="llm",
                        shortlist=ctx.shortlist, latency_ms=latency_ms)