# Docker

One image runs the whole app: extraction (`extraction/src`), matching (`matching/`), and the narrative check (`phase2_model/`), behind one web page.

| File | What it is |
|---|---|
| `Dockerfile` | Builds the image. The build context is the repo root. |
| `Dockerfile.dockerignore` | What may go into the image. Everything else, including the holdout file, stays out. |
| `compose.yaml` | Builds and runs it with one command. |

## Run it

From the repo root:

```
docker compose -f docker/compose.yaml up --build
```

Then open http://localhost:8080. The first start takes a minute or two while matching loads its history.

Without Compose:

```
docker build -f docker/Dockerfile -t tenth .
docker run -p 8080:8080 tenth
```

Set `TENTH_PASSWORD` to put a sign-in prompt in front of the page and the API. Leave it empty only on your own machine.

## Before you build

The image copies the trained models, so they must exist first:

- **Matching:** `matching/results/` (from the matching notebooks; already in git).
- **Narrative check:** `phase2_model/models/`. `classifier.joblib` is in git. The rewriter (`models/rewriter/`, flan-t5-small, about 300 MB) is not: copy in the trained folder from the phase 2 owner, or train it with `phase2_model/training/train_rewriter.py` (about 45 minutes on CPU, needs `phase2_model/data/`). Without it, rewrites come from rules. `compose.dev.yaml` doesn't mount `phase2_model/`, so a model change needs `--build`. See `phase2_model/README.md`.

`GET /health` shows which narrative-check rewriter loaded: `flan-t5 (fine-tuned)`, `rules`, or `off` with the reason.

## Extraction and AWS

`POST /extract` reads one upload (a photo, PDF, Word or text file, spreadsheet, `.eml` email, or `text` typed in) and returns its entries with their review reasons, plus matching's decisions for them. The page's **Upload a photo or file** button calls it.

It uses Textract for photos and scans, and Nova Pro with Qwen3 VL on Bedrock (us-west-2). Credentials come from your shell when the container starts and are never copied into the image:

```
eval "$(aws configure export-credentials --format env)"
docker compose -f docker/compose.yaml up --build
```

Without credentials, `/extract` still works with `use_aws=false`: the rule readers read typed inputs and spreadsheets for free, and every entry is flagged `read_by_rules`. Photos and scans need AWS. Each upload is read in a temporary folder that is deleted afterwards, so nothing from it is kept.

`GET /health` shows whether extraction loaded and which two models read uploads.

Optional settings (in `compose.yaml`): `TENTH_PASSWORD` adds a sign-in, `TENTH_OPS_LOG` saves the operations log to a file, and `TENTH_LOG_FILE_NAMES=1` shows file names in the log for debugging. Each setting has a one-line note in `compose.yaml`.

**Operations log.** Each upload and model call writes a line starting with `tenth-ops `: time, tokens, and review reasons, with no client information. To watch it: `docker compose -f docker/compose.yaml logs -f tenth | grep tenth-ops`.
