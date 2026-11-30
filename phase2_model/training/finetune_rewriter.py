"""Fine-tune the current rewriter (models/rewriter) on the hand-reviewed pairs, and compare it with the current one.

  python training/finetune_rewriter.py                # cross-validation, real-line check, saves the candidate
  python training/finetune_rewriter.py --no-cv        # skip cross-validation

Data: data/outputs/pairs_audit_reviewed_final.csv (never modified). Each row becomes the prompt the service builds:
  input     expanded with the shorthand bank first, as the service does (so "Rev" arrives as "Review")
  flags     the row's label: INCOMPLETE -> MISSING_PARTICIPANT / MISSING_SUBJECT from the target's placeholder
            (MISSING_SUBJECT if none); AMBIGUOUS_SHORTHAND kept only if ambiguous shorthand is still left after
            expanding; FORMATTING added for ALL CAPS lines, as the service does
  target    [SUGGESTED: name] becomes the plain placeholder: the rewriter never guesses a name
Skipped: rows marked source_ok / label_ok = N; JUNK and travel rows (the service doesn't rewrite them); rows with no
flag (the service only rewrites flagged lines); rows whose target has a placeholder the flags don't call for.

Scores
  cv          5-fold cross-validation on the reviewed rows (folds by input): current rewriter vs fine-tuned
                exact      the rewrite equals the reviewed target (after tidying)
                words      same words as the target, ignoring case and punctuation
                accepted   passes the service's safety check (review.safe_rewrite), so it would be shown
                wrong_shown  accepted but not the same words as the target
  real lines  real problem lines labeled with label_rules.md (no targets): how often each rewriter adds the
              placeholder the line needs, is accepted, or returns the line unchanged

Saves the fine-tuned model to data/outputs/rewriter_candidate/. models/rewriter is not touched.
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
from expand_shorthand import DEFAULT_BANK, expand_line, load_bank  # noqa: E402
from review import (PLACEHOLDER_RX, SEVERITY, allowed_words, is_caps, rewriter_prompt, safe_rewrite,  # noqa: E402
                    tidy)
from rule_flags import TRAVEL  # noqa: E402
from train_rewriter import SUGGESTED, suggested_kind  # noqa: E402

REVIEWED = os.path.join(ROOT, "data", "outputs", "pairs_audit_reviewed_final.csv")
KIND_FLAG = {"PARTICIPANT": "MISSING_PARTICIPANT", "SUBJECT": "MISSING_SUBJECT", "DOCUMENT": "VAGUE"}
FIXABLE = {"MISSING_PARTICIPANT", "MISSING_SUBJECT", "VAGUE", "AMBIGUOUS_SHORTHAND", "FORMATTING"}


def key(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(t).lower())).strip()


def words(t):
    return re.findall(r"[a-z0-9\[\]]+", PLACEHOLDER_RX.sub(lambda m: f" [{m.group(1).lower()}] ", str(t)).lower())


def load_reviewed(path, rules):
    d = pd.read_csv(path, encoding="utf-8")
    rows, skipped = [], {}
    def skip(why):
        skipped[why] = skipped.get(why, 0) + 1
    for r in d.to_dict("records"):
        if str(r.get("source_ok")).strip().upper() == "N" or str(r.get("label_ok")).strip().upper() == "N":
            skip("marked not OK"); continue
        raw = str(r["input"]).strip()
        labels = {x.strip().upper() for x in str(r["label"]).split("|") if x.strip()}
        if "JUNK" in labels or TRAVEL.match(raw):
            skip("junk or travel"); continue
        target = str(r["target"]).strip()
        if SUGGESTED.search(target):
            target = SUGGESTED.sub(f"[{suggested_kind(target)}]", target, count=1)
        kinds = set(PLACEHOLDER_RX.findall(target))
        e = expand_line(raw, rules)
        flags = {x for x in labels if x in FIXABLE}
        if "INCOMPLETE" in labels:
            flags |= ({KIND_FLAG[k] for k in kinds if k != "DOCUMENT"} or {"MISSING_SUBJECT"})
        if not e["ambiguous_shorthand"]:
            flags.discard("AMBIGUOUS_SHORTHAND")
        if is_caps(raw):
            flags.add("FORMATTING")
        if not flags:
            skip("no flag left (the service wouldn't rewrite it)"); continue
        if {KIND_FLAG[k] for k in kinds} - flags:
            skip("placeholder the flags don't call for"); continue
        line = tidy(e["text_expanded"])
        rows.append(dict(audit_id=r["audit_id"], flags=[f for f in SEVERITY if f in flags], line=line, raw=raw,
                         target=tidy(target), group=key(raw)))
    return rows, skipped


def real_lines(n=300, seed=0):
    """Real problem lines (label_rules.md labels) the service would send to the rewriter."""
    LL = os.path.join(ROOT, "data", "outputs", "llm_labels")
    X = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(LL, "to_label", "train_batch_*.csv")))])
    lab = pd.DataFrame([json.loads(l) for p in sorted(glob.glob(os.path.join(LL, "train_labels_*.jsonl")))
                        for l in open(p, encoding="utf-8") if l.strip()])
    rl = os.path.join(LL, "train_relabel.jsonl")
    if os.path.exists(rl):
        new = pd.DataFrame([json.loads(l) for l in open(rl, encoding="utf-8") if l.strip()]).set_index(["entry_id", "line_no"])
        lab = lab.set_index(["entry_id", "line_no"]); lab.update(new[["labels"]]); lab = lab.reset_index()
    D = X.merge(lab, on=["entry_id", "line_no"])
    out = []
    for r in D.to_dict("records"):
        f = [x for x in r["labels"] if x in {"MISSING_PARTICIPANT", "MISSING_SUBJECT", "VAGUE"}]
        if f and "JUNK" not in r["labels"]:
            if is_caps(r["line_raw"]):
                f.append("FORMATTING")
            out.append(dict(flags=[x for x in SEVERITY if x in f], line=tidy(r["line_expanded"]), raw=r["line_raw"]))
    random.Random(seed).shuffle(out)
    return out[:n]


def generate(model, tok, prompts, bs=32):
    model.eval(); res = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=192)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=128, num_beams=2)
        res += [tidy(x) for x in tok.batch_decode(out, skip_special_tokens=True)]
    return res


def finetune(base, rows, epochs, batch, lr, seed=0):
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForSeq2SeqLM.from_pretrained(base)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    data = [(rewriter_prompt(r["flags"], r["line"]), r["target"]) for r in rows]
    steps = max(1, int(np.ceil(len(data) / batch)) * epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / steps))
    model.train(); rng = random.Random(seed)
    for ep in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data), batch):
            b = data[i:i + batch]
            enc = tok([x[0] for x in b], return_tensors="pt", padding=True, truncation=True, max_length=192)
            lab = tok([x[1] for x in b], return_tensors="pt", padding=True, truncation=True, max_length=128).input_ids
            lab[lab == tok.pad_token_id] = -100
            model(**enc, labels=lab).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    return model, tok


def score(rows, preds, allowed):
    out = []
    for r, p in zip(rows, preds):
        same = words(p) == words(r["target"])
        acc = safe_rewrite(r["line"], p, allowed)
        out.append(dict(exact=p == r["target"], words=same, accepted=acc, wrong_shown=acc and not same))
    return pd.DataFrame(out).mean().round(3).to_dict()


def real_check(rows, preds, allowed):
    need = {"MISSING_PARTICIPANT": "[PARTICIPANT]", "MISSING_SUBJECT": "[SUBJECT]"}
    res = []
    for r, p in zip(rows, preds):
        want = [need[f] for f in r["flags"] if f in need]
        res.append(dict(accepted=safe_rewrite(r["line"], p, allowed), unchanged=key(p) == key(r["line"]),
                        any_placeholder=bool(PLACEHOLDER_RX.search(p)),
                        needed_placeholder=all(w in p for w in want) if want else np.nan,
                        vague_got_placeholder=bool(PLACEHOLDER_RX.search(p)) if "VAGUE" in r["flags"] else np.nan))
    return pd.DataFrame(res).mean().round(3).to_dict()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", default=os.path.join(ROOT, "models", "rewriter"))
    ap.add_argument("--reviewed", default=REVIEWED)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--no-cv", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "outputs", "rewriter_candidate"))
    a = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    rules = load_bank(DEFAULT_BANK); allowed = allowed_words(rules)
    rows, skipped = load_reviewed(a.reviewed, rules)
    print(f"reviewed rows used: {len(rows)}; skipped: {skipped}", flush=True)
    print("flags:", pd.Series([f for r in rows for f in r["flags"]]).value_counts().to_dict(), flush=True)

    tok0 = AutoTokenizer.from_pretrained(a.base); base = AutoModelForSeq2SeqLM.from_pretrained(a.base)
    t0 = time.time()
    if not a.no_cv:
        groups = sorted({r["group"] for r in rows}); random.Random(0).shuffle(groups)
        fold = {g: i % 5 for i, g in enumerate(groups)}
        P_cur, P_new, order = [], [], []
        for k in range(5):
            tr = [r for r in rows if fold[r["group"]] != k]; te = [r for r in rows if fold[r["group"]] == k]
            prompts = [rewriter_prompt(r["flags"], r["line"]) for r in te]
            P_cur += generate(base, tok0, prompts)
            m, t = finetune(a.base, tr, a.epochs, a.batch, a.lr)
            P_new += generate(m, t, prompts); order += te
            print(f"  fold {k + 1}/5 done, {(time.time() - t0) / 60:.1f} min", flush=True)
        print("\n=== reviewed rows, 5-fold cross-validation")
        print("  current rewriter  ", score(order, P_cur, allowed))
        print("  fine-tuned        ", score(order, P_new, allowed))
        pd.DataFrame(dict(flags=[",".join(r["flags"]) for r in order], line=[r["line"] for r in order],
                          target=[r["target"] for r in order], current=P_cur, finetuned=P_new)).to_csv(
            os.path.join(ROOT, "data", "outputs", "rewriter_cv_predictions.csv"), index=False)

    model, tok = finetune(a.base, rows, a.epochs, a.batch, a.lr)
    R = real_lines()
    prompts = [rewriter_prompt(r["flags"], r["line"]) for r in R]
    pc, pn = generate(base, tok0, prompts), generate(model, tok, prompts)
    print(f"\n=== {len(R)} real problem lines (no targets; labeled with label_rules.md)")
    print("  current rewriter  ", real_check(R, pc, allowed))
    print("  fine-tuned        ", real_check(R, pn, allowed))
    pd.DataFrame(dict(flags=[",".join(r["flags"]) for r in R], line=[r["line"] for r in R], current=pc,
                      finetuned=pn)).to_csv(os.path.join(ROOT, "data", "outputs", "rewriter_real_predictions.csv"), index=False)
    model.save_pretrained(a.out); tok.save_pretrained(a.out)
    print(f"\nsaved the fine-tuned rewriter to {a.out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
