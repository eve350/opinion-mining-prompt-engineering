"""Step 3 - Prompt templates.

Seven prompt configurations, applied identically to every LLM:

  code           paradigm    examples  domain context  reasoning
  ZS             zero-shot   -         no              direct label
  ZS-CTX         zero-shot   -         yes             direct label
  FS-R           few-shot    random    no              direct label
  FS-R-CTX       few-shot    random    yes             direct label
  FS-H-CTX       few-shot    hard      yes             direct label   (teacher feedback)
  COT-ZS-CTX     zero-shot   -         yes             cues + label   (teacher feedback)
  COT-FS-H-CTX   few-shot    hard      yes             cues + label   (teacher feedback)

The first four reproduce the 2x2 design of the proposal. The last three answer
the teacher's feedback: harder few-shot examples and a lightweight chain-of-thought.
Best practices: explicit role (system prompt), short precise instructions, fixed output
format, '###' markers separating instruction / examples / review.
"""
from dataclasses import dataclass

from src.fewshot import load_shots


@dataclass(frozen=True)
class PromptConfig:
    code: str
    shots: str | None      # None, "random" or "hard"
    context: bool
    cot: bool


CONFIGS = {c.code: c for c in [
    PromptConfig("ZS", None, False, False),
    PromptConfig("ZS-CTX", None, True, False),
    PromptConfig("FS-R", "random", False, False),
    PromptConfig("FS-R-CTX", "random", True, False),
    PromptConfig("FS-H-CTX", "hard", True, False),
    PromptConfig("COT-ZS-CTX", None, True, True),
    PromptConfig("COT-FS-H-CTX", "hard", True, True),
]}

SYSTEM_PROMPT = "You are a sentiment analysis assistant."

DEFINITIONS_GENERIC = (
    "Classify the sentiment of the text into one of two classes.\n"
    "- positive: the text expresses a favorable sentiment.\n"
    "- negative: the text expresses an unfavorable sentiment."
)
DEFINITIONS_CONTEXT = (
    "The text is a movie review written by a user of the IMDB website.\n"
    "Classify the reviewer's overall opinion of the movie into one of two classes.\n"
    "- positive: the reviewer liked the movie (rating 7 to 10 out of 10).\n"
    "- negative: the reviewer disliked the movie (rating 1 to 4 out of 10)."
)
FORMAT_LABEL = "Answer with exactly one word: positive or negative. Do not write anything else."
FORMAT_COT = (
    "First write one short sentence that notes the key sentiment cues "
    "(for example contrast, negation, sarcasm or mixed opinions). Then give the final label.\n"
    "Use exactly this format:\n"
    "Cues: <one short sentence>\n"
    "Label: <positive or negative>"
)


def _examples_block(cfg: PromptConfig) -> str:
    if cfg.shots is None:
        return ""
    lines = ["### Examples ###"]
    for s in load_shots(cfg.shots):
        lines.append(f"Review: {s['text']}")
        if cfg.cot:
            lines.append(f"Cues: {s['cue']}")
            lines.append(f"Label: {s['label']}")
        else:
            lines.append(f"Sentiment: {s['label']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def build_user_prompt(cfg: PromptConfig, review: str) -> str:
    instruction = DEFINITIONS_CONTEXT if cfg.context else DEFINITIONS_GENERIC
    fmt = FORMAT_COT if cfg.cot else FORMAT_LABEL
    noun = "Review" if cfg.context else "Text"
    return (f"### Instruction ###\n{instruction}\n{fmt}\n\n"
            f"{_examples_block(cfg)}"
            f"### {noun} to classify ###\n{review}\n")


if __name__ == "__main__":          # print every configuration for a quick visual check
    for code, cfg in CONFIGS.items():
        print("=" * 30, code, "=" * 30)
        print(build_user_prompt(cfg, "<review text>"))
