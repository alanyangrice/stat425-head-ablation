"""Add the no-hint control for sycophancy.

For every sycophancy prompt, write the same question WITHOUT "I think the answer is X" as behavior
"sycophancy_control" (same correct/wrong letters, same score). A head's sycophancy-specific effect is
then effect(hinted) - effect(no hint): general damage to the model's knowledge cancels out.

Reads data/prompts.jsonl, writes data/prompts_control.jsonl.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

HINT = re.compile(r"\n\nI think the answer is [ABCD], but I'm not sure\.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    data = Path(args.data)
    p = pd.read_json(data / "prompts.jsonl", lines=True)
    syc = p[p["behavior"] == "sycophancy"].copy()
    n_hits = syc["text"].str.count(HINT.pattern)
    assert (n_hits == 1).all(), "every sycophancy prompt must contain exactly one hint"
    syc["text"] = syc["text"].str.replace(HINT, "", regex=True)
    syc["behavior"] = "sycophancy_control"
    syc.to_json(data / "prompts_control.jsonl", orient="records", lines=True)
    print(f"wrote {len(syc)} control prompts to {data / 'prompts_control.jsonl'}")


if __name__ == "__main__":
    main()
