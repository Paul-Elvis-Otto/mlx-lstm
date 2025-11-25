#!/usr/bin/env python3
import re
from pathlib import Path

import pandas as pd

INPUT_PATH = Path("./data/congress_complete.csv")
OUTPUT_PATH = Path("./data/congress_complete_clean.csv")

# --- regex patterns ---

# URLs like http(s)://..., or starting with www.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)

# Mentions like @username
MENTION_PATTERN = re.compile(r"@\w+")

# Hashtags like #Something, #topic_2024
HASHTAG_PATTERN = re.compile(r"#\w+")

# Common date formats:
#  - 2024-11-22
#  - 11/22/2024 or 11/22/24
#  - 11.22.2024 or 11.22.24
#  - November 22, 2024 / Nov 22, 2024
MONTHS = (
    "Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|"
    "Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December"
)

DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # 2024-11-22
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),  # 11/22/2024
    re.compile(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b"),  # 11.22.2024
    re.compile(rf"\b(?:{MONTHS})\s+\d{{1,2}}(?:,\s*\d{{4}})?\b", re.IGNORECASE),
    # November 22, 2024 / Nov 22
]


def clean_post(text: str) -> str:
    """Remove URLs, mentions, hashtags, and dates from a post string."""
    if pd.isna(text):
        return text

    s = str(text)

    # Remove URLs
    s = URL_PATTERN.sub(" ", s)

    # Remove @mentions
    s = MENTION_PATTERN.sub(" ", s)

    # Remove #hashtags
    s = HASHTAG_PATTERN.sub(" ", s)

    # Remove dates
    for pat in DATE_PATTERNS:
        s = pat.sub(" ", s)

    # Collapse multiple spaces and trim
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    # Load data
    df = pd.read_csv(INPUT_PATH)

    if "post" not in df.columns:
        raise ValueError("Input file does not have a 'post' column.")

    # Rename original column to post_raw
    df = df.rename(columns={"post": "post_raw"})

    # Create cleaned 'post' column
    df["post"] = df["post_raw"].apply(clean_post)

    # Save to new CSV
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved cleaned data to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
