# Narrative check (stage 2)

Reviews a time entry's narrative the way a fee examiner would, and suggests a fix. It runs inside the app as
`POST /review`, after matching (`../matching/`).

## What happens to one entry

```
narrative + hours
   │
   1. Split        split_block.py       block entry → task lines, with each task's hours
   2. Expand       expand_shorthand.py  "rev corr w/ UCC" → "review correspondence with UCC"; ambiguous shorthand is flagged
   3. Classify     review.py            each line gets flags (VAGUE, MISSING_SUBJECT, ...)
   4. Rewrite      review.py            flagged lines get a suggestion, with [PARTICIPANT] / [SUBJECT] / [DOCUMENT] for missing facts
   5. Assemble     assemble.py          one block entry (default), or separate entries if "no block billing" is chosen
   6. Re-check     review.py            lists the open placeholders, with candidates from the entry and the matter's history
   │
suggested narrative + what the timekeeper still has to fill in
```

Steps 1, 2, 5 and 6 are rules. Steps 3 and 4 use the trained models in `models/`. The rewriter never guesses a name:
it writes a placeholder, and candidates are shown for the timekeeper to choose.

## Folders

```
phase2_model/
├── pipeline/        the code the app runs (steps 1–6); the Docker image copies this folder and models/
├── models/          trained models the app loads
├── training/        scripts that build training data, train the models, and score them
└── data/
    ├── raw/         inputs, not in git
    └── outputs/     everything training/ generates, not in git
```

### `pipeline/`

| File | Step | What it does |
|---|---|---|
| `split_block.py` | 1 | Splits a block entry into task lines whose hours add up to the total |
| `expand_shorthand.py` | 2 | Expands unambiguous shorthand from the shorthand bank; reports ambiguous shorthand ("rev") |
| `review.py` | 3, 4, 6 | Runs the whole check: `Reviewer("models").review(narrative, hours)` |
| `assemble.py` | 5 | Puts the task lines back into one entry, or separate entries |
| `rule_flags.py` | 3 | Exact rules: JUNK for travel and expenses, CLERICAL for filing and scheduling, VAGUE for generic material alone ("Review documents") |

### `models/`

| File | What it is |
|---|---|
| `classifier.joblib` | Line classifier (TF-IDF + sentence embeddings, logistic regression), trained on real labeled lines. In git |
| `rewriter/` | Rewriter (flan-t5-small, about 300 MB). Not in git; without it, the app rewrites with rules |
| `shorthand_bank.csv` | The shorthand bank the models were built with |
| `metadata.json`, `*_report.json` | What each model was trained on and how it scored |
| `*predictions*.csv`, `*.log` | Scoring and training output. Not in git |

### `data/raw/` (inputs)

| File | What it is |
|---|---|
| `time_entries_clean_balanced.csv` | 22,270 real time entries from court fee filings (8 cases). The training source |
| `label_sample_labeled_gold.csv` | 240 real entries labeled by hand (Ashley, Serina). **The test set: never train on it** |
| `shorthand_bank_v2.csv` | Shorthand and expansions used by step 2 (`shorthand_bank.csv` is the older version) |
| `examiner_paragraphs.csv` | Fee examiner report text. Reference only; no script here uses it |

### `data/outputs/` (generated)

| Path | Made by | What it is |
|---|---|---|
| `time_entries_decontaminated.csv` | `decontaminate.py` | The balanced entries with anything matching gold removed (`_removed.csv` lists what and why) |
| `pairs/` | `make_pairs.py` | Synthetic training pairs: `pairs_train.jsonl`, `pairs_dev.jsonl`, plus blocks for scoring the splitter |
| `eval_splitter/` | `eval_splitter.py` | Splitter scores on synthetic blocks and on gold |
| `pairs_audit_v1.csv`, `pairs_audit_reviewed_final.csv` | by hand | A hand review of 160 synthetic pairs. Not used for training |
| `llm_labels/` | `prepare_lines.py`, `sample_lines.py`, labelers | Labeled real lines, gold lines, the trained classifier (below) |

### `training/`

| File | What it does |
|---|---|
| `decontaminate.py` | Removes gold entries from the training source |
| `make_pairs.py` | Builds synthetic training pairs by damaging good lines on purpose |
| `eval_splitter.py` | Scores the splitter |
| `train_rewriter.py` | Fine-tunes the rewriter on `pairs/`, saves to `models/rewriter/` |
| `label_rules.md` | The label rule book: what counts as OK, VAGUE, MISSING_SUBJECT, MISSING_PARTICIPANT, CLERICAL, JUNK |
| `prepare_lines.py` | Splits and expands entries into lines for labeling, with the app's own code |
| `compare_gold.py` | Scores line labels against gold, and lists disagreements |
| `sample_lines.py` | Picks real training lines to label (even across cases, all travel / expense lines, extra likely problems) |
| `train_line_classifier.py` | Trains and compares classifiers on the labeled lines, scores them on gold |

## How the classifier is built

Real task lines, labeled by reading them against the rule book (`training/label_rules.md`), then a model trained on
those labels. Run from `phase2_model/`:

```
python training/decontaminate.py        # remove gold entries from the training source
python training/prepare_lines.py        # gold entries -> lines (split + expanded), and a rules half / test half
python training/sample_lines.py         # 2,000 real training lines to label, in batches of 400
#   label each batch by reading it against label_rules.md -> data/outputs/llm_labels/train_labels_*.jsonl
python training/train_line_classifier.py   # compare models, score on gold, save the best
#   copy data/outputs/llm_labels/model/classifier.joblib to models/
```

```
time_entries_decontaminated.csv ──sample_lines──▶ 2,000 lines ──labeled with label_rules.md──▶ train_line_classifier ──▶ models/
label_sample_labeled_gold.csv  ──prepare_lines──▶ gold lines ─────────────── (scoring only) ──────────────────────────▶ report
```

The model (`tfidf_emb_lr`) averages two logistic regressions: one on TF-IDF words and characters, one on sentence
embeddings (all-MiniLM-L6-v2, the same model matching uses, already in the Docker image). `pipeline/rule_flags.py` adds
JUNK for travel and expenses and CLERICAL for filing and scheduling; both rules agree with every training label they
fire on. The labels in this round were made by Claude agents that could read only the rule book and the lines.

The rewriter (`train_rewriter.py`, flan-t5-small) is still trained on the old synthetic pairs from `make_pairs.py`.

## Status

Gold single entries (one task, so gold's label is that task's label), the app's whole path:

| | Precision | Recall | F1 | Good entries flagged |
|---|---|---|---|---|
| Old classifier (synthetic pairs) | 0.85 | 0.46 | 0.60 | 7% |
| **Current: tfidf_emb_lr + rules**, test half (79 entries) | 0.82 | 0.89 | **0.86** | 17% |
| Current, all gold single entries (165) | 0.85 | 0.82 | 0.84 | 15% |
| The rule-book labels themselves, test half | 0.82 | 0.97 | 0.89 | 19% |

- **Somewhat optimistic.** Some rule changes (witness interviews, named legal issues, status of a named piece of work)
  were made after reading test-half errors. A fresh hand-labeled set would give a clean number.
- **Block entries aren't scored:** gold labels whole entries, and the app flags each task on its own.
- **More labels would still help.** The learning curve was still rising at 2,000 lines (0.70 at 500, 0.86 at 2,000).
  MISSING_SUBJECT and MISSING_PARTICIPANT are weakest (about 55 examples each).
- **In the app**, CLERICAL lines keep their text (rewording can't fix admin work) and show as `clerical` in the export's
  flags column. JUNK lines get the page's "Not billable?" card. VAGUE lines get a suggestion only when the rewriter adds
  a placeholder, which it often doesn't for general subjects ("case status").

## `data/outputs/llm_labels/`

| File | What it is |
|---|---|
| `to_label/gold_lines.csv` | Gold entries as lines, no labels: what a labeler sees |
| `gold_key.csv` | The human label per gold entry and its half. Labelers never see this |
| `gold_line_labels_test.jsonl` | Rule-book labels on the gold test half (the final rules), scored by `compare_gold.py` |
| `to_label/train_batch_*.csv`, `train_sample.csv` | The 2,000 training lines (and why each was picked) |
| `train_labels_*.jsonl` | Their labels; `train_relabel.jsonl` overrides the 161 lines relabeled after a rule change |
| `model/` | Written by `train_line_classifier.py`: the newly trained classifier, before you copy it to `models/` |
