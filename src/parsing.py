"""Step 4 - Output parsing and reliability checks.

Each raw model output gets three fields:
  * strict_ok : the output follows the requested format exactly
                (direct prompts: the single word 'positive'/'negative', punctuation and case ignored;
                 CoT prompts: a 'Label: positive|negative' line is present);
  * pred      : the label recovered by a lenient parser, or 'invalid';
  * invalid_type : why the output is invalid ('neutral', 'both labels', 'no label', 'empty').

'invalid' predictions are kept in the metrics and always count as errors, so a model that
answers 'neutral' is penalised instead of silently dropped.
"""
import re

from src import config as C

WORD_RE = re.compile(r"\b(positive|negative)\b", re.I)
LABEL_LINE_RE = re.compile(r"label\s*[:\-]\s*\**\s*(positive|negative)\b", re.I)
NEUTRAL_RE = re.compile(r"\b(neutral|mixed)\b", re.I)


def parse_output(raw: str, cot: bool) -> dict:
    text = (raw or "").strip()
    if not text:
        return {"strict_ok": False, "pred": C.INVALID, "invalid_type": "empty"}

    if cot:
        m = LABEL_LINE_RE.search(text)
        if m:
            return {"strict_ok": True, "pred": m.group(1).lower(), "invalid_type": ""}
        strict_ok = False
    else:
        cleaned = re.sub(r"[^a-z]", "", text.lower())
        if cleaned in C.LABELS:
            return {"strict_ok": True, "pred": cleaned, "invalid_type": ""}
        strict_ok = False

    # Lenient recovery: exactly one of the two labels appears in the answer
    found = {w.lower() for w in WORD_RE.findall(text)}
    if len(found) == 1:
        return {"strict_ok": strict_ok, "pred": found.pop(), "invalid_type": ""}
    if NEUTRAL_RE.search(text):
        kind = "neutral"
    elif len(found) == 2:
        kind = "both labels"
    else:
        kind = "no label"
    return {"strict_ok": strict_ok, "pred": C.INVALID, "invalid_type": kind}


if __name__ == "__main__":
    tests = [("Positive.", False), ("negative", False), ("The sentiment is negative.", False),
             ("Neutral", False), ("positive or negative", False), ("", False),
             ("Cues: sarcasm.\nLabel: negative", True), ("Cues: mixed.\nLabel: neutral", True)]
    for raw, cot in tests:
        print(repr(raw), "->", parse_output(raw, cot))
