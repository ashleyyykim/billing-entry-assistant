"""Compare line labels (from label_rules.md) with the human gold labels.

  python training/compare_gold.py                     # the test half, with the final rule-book labels
  python training/compare_gold.py --half rules --labels <labels.jsonl>   # a new labeling round, with disagreements

Gold: GOOD / SPECIFIC = no problem; VAGUE, MISSING_SUBJECT, CLERICAL, JUNK = problem. DENSE_SHORTHAND entries are left
out, since shorthand is handled before this step.

Gold has one label per entry, so the score is split:
  single entries   one task (gold says not block billed, and the splitter finds one line): the gold label is that
                   task's label, so this is the fair test of the task labels
  block entries    several tasks, labeled one by one. Gold labels the whole entry, so this is shown for reference only,
                   as "any task flagged"
The current classifier (models/) is scored on the same entries for comparison.
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
OUT = os.path.join(ROOT, "data", "outputs", "llm_labels")
GOLD = os.path.join(ROOT, "data", "raw", "label_sample_labeled_gold.csv")
PROBLEM = {"VAGUE", "MISSING_SUBJECT", "MISSING_PARTICIPANT", "CLERICAL", "JUNK"}


def prf(p, t):
    tp = (p & t).sum(); a, b = tp / max(p.sum(), 1), tp / max(t.sum(), 1)
    return a, b, 2 * a * b / max(a + b, 1e-9)


def line(name, pred, y):
    a, b, f = prf(pred.values, y.values)
    return f"  {name:22s} P {a:.2f}  R {b:.2f}  F1 {f:.2f}  good flagged {pred[~y].mean():.0%}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--half", choices=["rules", "test", "all"], default="test")
    ap.add_argument("--labels", default=os.path.join(OUT, "gold_line_labels_test.jsonl"))
    a = ap.parse_args()

    lines = pd.read_csv(os.path.join(OUT, "to_label", "gold_lines.csv"))
    key = pd.read_csv(os.path.join(OUT, "gold_key.csv")).set_index("entry_id")
    key["block_billed"] = pd.read_csv(GOLD).set_index("sample_id").block_billed
    keep = key[(key.quality_label != "DENSE_SHORTHAND") & ((key.half == a.half) if a.half != "all" else True)]
    lines = lines[lines.entry_id.isin(keep.index)]

    lab = pd.DataFrame([json.loads(l) for l in open(a.labels, encoding="utf-8") if l.strip()])
    lines = lines.merge(lab, on=["entry_id", "line_no"], how="left")
    if lines.labels.isna().any():
        raise SystemExit(f"{lines.labels.isna().sum()} lines in the {a.half} half have no label")
    lines["problem"] = lines.labels.map(lambda L: bool(set(L) & PROBLEM))

    from review import Reviewer
    rv = Reviewer(os.path.join(ROOT, "models"), use_rewriter=False)
    p = rv.classify(list(lines.line_expanded))
    lines["current"] = [any(v >= rv.thresholds.get(f, .5) for f, v in q.items()) for q in p]

    E = lines.groupby("entry_id").agg(labels=("problem", "any"), current=("current", "any"), n=("line_no", "size")).join(keep)
    E["single"] = (E.n == 1) & (E.block_billed != "Y")
    y = ~E.quality_label.isin(["GOOD", "SPECIFIC"])

    print(f"{a.half} half, {os.path.basename(a.labels)}")
    for name, m in (("single entries (the fair test)", E.single), ("block entries (reference: any task flagged)", ~E.single)):
        print(f"\n{name}: {m.sum()} entries, {y[m].sum()} problems in gold")
        print(line("labels", E.labels[m], y[m]))
        print(line("current classifier", E.current[m], y[m]))
        print("  caught per gold label:", {k: f"{E.labels[m & (E.quality_label == k)].mean():.0%} of {(m & (E.quality_label == k)).sum()}"
                                          for k in sorted(E.quality_label[m].unique())})

    if a.half != "test":
        base = os.path.splitext(os.path.basename(a.labels))[0].replace("gold_line_labels", "disagreements")
        rows = []
        for eid, r in E[E.labels != y].iterrows():
            s = lines[lines.entry_id == eid]
            rows.append(dict(entry_id=eid, single=r.single, gold=r.quality_label, gold_note=r.notes,
                             labels_say="problem" if r.labels else "ok",
                             tasks=" || ".join(f"[{'/'.join(x.labels)} {x.hours if pd.notna(x.hours) else '?'}h] {x.line_expanded}"
                                               + (f"  <{x.reason}>" if x.reason else "") for x in s.itertuples()),
                             verdict="", note=""))
        path = os.path.join(OUT, f"{base}_{a.half}.csv")
        pd.DataFrame(rows).sort_values("single", ascending=False).to_csv(path, index=False)
        print(f"\n{len(rows)} disagreements ({sum(r['single'] for r in rows)} single) -> {path}")


if __name__ == "__main__":
    main()
