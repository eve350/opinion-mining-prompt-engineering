"""Step 1 - Data preparation.

Loads the IMDB 50k CSV, cleans the text, removes duplicates, makes a stratified 50/50
train/test split, and draws the balanced evaluation subset used by every method.

Usage:
    python -m src.data            # downloads the CSV if missing, then writes data/*.csv
"""
import html
import re
import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config as C

TAG_RE = re.compile(r"<[^>]+>")               # <br /> and other HTML tags
SPECIAL_RE = re.compile(r"[^\w\s.,!?;:'\"()\-/&%$*]")  # unusual symbols (keeps normal punctuation)
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Remove HTML tags, unusual symbols and extra whitespace. Case and punctuation are kept,
    because LLMs use them as sentiment cues (e.g. '!!!', capital letters)."""
    text = html.unescape(text)
    text = TAG_RE.sub(" ", text)
    text = SPECIAL_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def shorten(text: str, max_words: int = C.MAX_WORDS) -> str:
    """Keep the first HEAD_WORDS and last TAIL_WORDS words of very long reviews."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:C.HEAD_WORDS]) + " [...] " + " ".join(words[-C.TAIL_WORDS:])


def load_raw() -> pd.DataFrame:
    if not C.RAW_CSV.exists():
        print(f"Downloading IMDB CSV to {C.RAW_CSV} ...")
        C.DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(C.RAW_CSV_URL, C.RAW_CSV)
    df = pd.read_csv(C.RAW_CSV)
    df.columns = ["review", "sentiment"]
    return df


def prepare() -> None:
    df = load_raw()
    n_raw = len(df)
    df["text"] = df["review"].astype(str).map(clean_text)
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["label"] = df["sentiment"].str.lower().str.strip()
    df["n_words"] = df["text"].str.split().str.len()
    df = df[["text", "label", "n_words"]]
    print(f"Raw reviews: {n_raw} | after de-duplication: {len(df)}")

    train, test = train_test_split(df, test_size=0.5, stratify=df["label"], random_state=C.SEED)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    train.insert(0, "id", [f"tr{i:05d}" for i in range(len(train))])
    test.insert(0, "id", [f"te{i:05d}" for i in range(len(test))])

    # Balanced evaluation subset: same reviews for every model and prompt configuration
    subset = (test.groupby("label", group_keys=False)
                  .sample(n=C.TEST_SIZE_PER_CLASS, random_state=C.SEED)
                  .sample(frac=1, random_state=C.SEED)       # shuffle positives and negatives
                  .reset_index(drop=True))
    subset["text_model"] = subset["text"].map(shorten)       # text actually sent to every method
    subset["shortened"] = subset["n_words"] > C.MAX_WORDS

    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(C.TRAIN_CSV, index=False)
    test.to_csv(C.TEST_FULL_CSV, index=False)
    subset.to_csv(C.TEST_SUBSET_CSV, index=False)
    print(f"Train: {len(train)} | Test: {len(test)} | Evaluation subset: {len(subset)} "
          f"({subset['label'].value_counts().to_dict()}), shortened: {int(subset['shortened'].sum())}")


def load_subset() -> pd.DataFrame:
    return pd.read_csv(C.TEST_SUBSET_CSV)


if __name__ == "__main__":
    prepare()
