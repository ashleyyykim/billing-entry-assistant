"""Split and expand entries into task lines for labeling, with the same code the app runs (review.py).

  python training/prepare_lines.py            # the gold set

Writes to data/outputs/llm_labels/:
  to_label/gold_lines.csv   one row per task line, no labels: what the labeler sees
  gold_key.csv              the human label per entry and its half (rules / test); the labeler never sees this

The halves keep cases and labelers balanced. The rules half is for reading disagreements and adjusting
label_rules.md; the test half is scored once, at the end.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # phase2_model/
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from expand_shorthand import DEFAULT_BANK, expand_line, load_bank  # noqa: E402
from review import tidy  # noqa: E402
from split_block import split_entry  # noqa: E402


def to_lines(narrative, hours, rules):
    """The task lines review.py classifies: split, tidied, empty pieces dropped, shorthand expanded."""
    rec = split_entry(narrative or "", hours)
    out = []
    for ln in rec["lines"]:
        t = tidy(ln["text"])
        if not t.strip(" .;,"):
            continue
        e = expand_line(t, rules)
        out.append(dict(hours=ln.get("hours"), line_raw=t, line_expanded=e["text_expanded"],
                        ambiguous_shorthand="|".join(x["found"] for x in e["ambiguous_shorthand"])))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gold", default=os.path.join(ROOT, "data", "raw", "label_sample_labeled_gold.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "outputs", "llm_labels"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rules = load_bank(DEFAULT_BANK)
    g = pd.read_csv(a.gold)

    rows = []
    for r in g.to_dict("records"):
        lines = to_lines(str(r["narrative"]), r["hours"], rules)
        whole = " | ".join(l["line_expanded"] for l in lines)
        for i, l in enumerate(lines, 1):
            rows.append(dict(entry_id=r["sample_id"], line_no=i, n_lines=len(lines), entry_hours=r["hours"],
                             entry_expanded=whole, **l))

    rng = np.random.default_rng(a.seed)
    half = {}
    for _, s in g.groupby(["case_name", g.labeler.fillna("none")]):
        ids = list(rng.permutation(s.sample_id.values))
        for i, x in enumerate(ids):
            half[x] = "rules" if i % 2 == 0 else "test"
    key = g[["sample_id", "quality_label", "hours", "case_name", "labeler", "notes"]].rename(columns={"sample_id": "entry_id"})
    key["half"] = key.entry_id.map(half)

    os.makedirs(os.path.join(a.out, "to_label"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "to_label", "gold_lines.csv"), index=False)
    key.to_csv(os.path.join(a.out, "gold_key.csv"), index=False)
    print(f"{len(g)} entries -> {len(rows)} lines; halves {key.half.value_counts().to_dict()}; "
          f"entries with no lines: {len(g) - len({r['entry_id'] for r in rows})}")


if __name__ == "__main__":
    main()
