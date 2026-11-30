"""Pick real task lines from the training source for labeling with label_rules.md.

  python training/sample_lines.py              # 2,000 lines in 5 batches of 400

Source: data/outputs/time_entries_decontaminated.csv (gold already removed), split and expanded with the app's own
code (prepare_lines.to_lines). Then:
  - duplicate lines are dropped (case and punctuation ignored), and so is any line that matches a gold line
  - every travel / expense line is kept, so JUNK has enough examples
  - up to a third of the sample are lines more likely to have a problem (short, admin verbs, general subjects,
    communications with no "regarding"), so VAGUE, CLERICAL and MISSING_* have enough examples
  - the rest are random lines
  - every group is spread evenly over the 8 cases
The heuristics only choose which lines get labeled; the labels come from the labeler reading each line.

Writes data/outputs/llm_labels/to_label/train_batch_01.csv ... and train_sample.csv (all, with why each was picked).
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "pipeline")]
from expand_shorthand import DEFAULT_BANK, load_bank  # noqa: E402
from prepare_lines import to_lines  # noqa: E402

TRAVEL_EXPENSE = re.compile(r"^(?:non-?working\s+|local\s+)?travel|\b(?:uber|lyft|taxi|cab|car service|hotel|lodging|"
                            r"airfare|airplane|flight|train fare|amtrak|parking|mileage|meals?|dinner|lunch|breakfast|"
                            r"transportation|booking fee)\b", re.I)
LIKELY = re.compile(r"\b(?:issues|matters|status|strategy|strategize|next steps|work ?streams?|workplan|wip|staffing|"
                    r"various|general|miscellaneous|attention to|follow up|work on|documents|materials|articles|press|"
                    r"file and serve|e-?file|filed|serve|calendar|docket|schedul\w*|circulate|upload|download|"
                    r"bates|index|organize|compile|meeting)\b", re.I)
COMM = re.compile(r"^(?:e-?mails?|correspond\w*|calls?|telephone\w*|conference|confer\w*|meet\w*|discuss\w*|"
                  r"communicat\w*)\b", re.I)
SUBJ = re.compile(r"\b(?:regarding|re|concerning|about|on|relating|related|in connection)\b", re.I)


def key(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(t).lower())).strip()


def spread(df, n, rng):
    """n rows, as even as possible over the cases."""
    if len(df) <= n:
        return df
    per = df.groupby("case").size()
    take = pd.Series(0, index=per.index)
    left = n
    while left > 0:                                    # fill small cases first, share the rest
        open_ = per[take < per].index
        share = max(left // len(open_), 1)
        for c in open_:
            add = min(share, per[c] - take[c], left)
            take[c] += add; left -= add
            if left == 0:
                break
    return pd.concat([g.sample(take[c], random_state=int(rng.integers(1e9))) for c, g in df.groupby("case")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=os.path.join(ROOT, "data", "outputs", "time_entries_decontaminated.csv"))
    ap.add_argument("--gold_lines", default=os.path.join(ROOT, "data", "outputs", "llm_labels", "to_label", "gold_lines.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "outputs", "llm_labels", "to_label"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rules = load_bank(DEFAULT_BANK)

    d = pd.read_csv(a.source)
    d = d[~d.Narrative.astype(str).map(key).duplicated()]
    rows = []
    for r in d.to_dict("records"):
        lines = to_lines(str(r["Narrative"]), r["Hours"], rules)
        whole = " | ".join(l["line_expanded"] for l in lines)
        for i, l in enumerate(lines, 1):
            rows.append(dict(entry_id=r["Time ID"], line_no=i, n_lines=len(lines), entry_hours=r["Hours"],
                             entry_expanded=whole, case=r["SOURCE: Case"], **l))
    L = pd.DataFrame(rows)
    n_all = len(L)
    gold = set(pd.read_csv(a.gold_lines).line_expanded.map(key))
    L["k"] = L.line_expanded.map(key)
    L = L[(L.k.str.len() > 0) & ~L.k.isin(gold)].drop_duplicates("k")

    t = L.line_expanded
    L["why"] = np.where(t.str.contains(TRAVEL_EXPENSE), "travel_expense",
               np.where(t.str.contains(LIKELY) | (t.str.split().str.len() <= 6) | (t.str.contains(COMM) & ~t.str.contains(SUBJ)),
                        "likely_problem", "random"))
    te = L[L.why == "travel_expense"]
    te = spread(te, min(len(te), a.n // 10), rng)
    lp = spread(L[L.why == "likely_problem"], a.n // 3, rng)
    rest = spread(L[L.why == "random"], a.n - len(te) - len(lp), rng)
    S = pd.concat([te, lp, rest]).sample(frac=1, random_state=a.seed).reset_index(drop=True)

    os.makedirs(a.out, exist_ok=True)
    cols = ["entry_id", "line_no", "n_lines", "entry_hours", "entry_expanded", "hours", "line_raw", "line_expanded",
            "ambiguous_shorthand"]
    S[cols + ["case", "why"]].to_csv(os.path.join(a.out, "train_sample.csv"), index=False)
    for b, i in enumerate(range(0, len(S), a.batch), 1):
        S.iloc[i:i + a.batch][cols].to_csv(os.path.join(a.out, f"train_batch_{b:02d}.csv"), index=False)
    print(f"{len(d)} entries -> {n_all} lines -> {len(L)} unique, not in gold; picked {len(S)}: "
          f"{S.why.value_counts().to_dict()}")
    print("per case:", S.case.value_counts().to_dict())


if __name__ == "__main__":
    main()
