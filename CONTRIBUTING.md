# Contributing

Thanks for your interest in DogID. This project is a research-grade prototype, so small, focused changes with a
clear description are the easiest to review.

## Before you start

- Open an issue for anything larger than a typo or a one-line fix, so the approach can be agreed first.
- Keep the pull request scoped to one concern. Separate refactors from behaviour changes.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-api.txt   # only for the REST service
```

Run an app from its own directory, since each variant imports its local `det5.py`, `nose_detector.py` and
`video_engine.py` copies:

```bash
cd vidog_pure_cosine_similarity && streamlit run app.py --server.port 8502
cd vidog_train_model            && streamlit run app.py --server.port 8503
```

## Repository conventions

- **Do not share modules across variants.** The duplicated `det5.py`, `nose_detector.py` and `video_engine.py`
  files are intentional: each application can evolve its own copy. Import from the local folder only.
- **Keep each variant's thresholds in its own `matcher.py`.** The 80/20 nose-body weighting, the 0.68 open-set gate
  and the acceptance thresholds are per-variant constants; do not hoist them into a shared config without a
  migration plan for existing galleries.
- **Keep the UI, API and matcher in sync.** A scoring change belongs in the variant's `matcher.py` (and its API
  documentation in `docs/HANDOFF.md`), not in the Streamlit layer.
- **Gallery compatibility matters.** New enrollments write `.npz` bundles plus `meta.json`; legacy per-frame
  `.npy` galleries are still read by both matchers, so changes must keep that path working.
- **Never commit** gallery contents (`data/gallery_v2/`), local datasets, videos, credentials or `.env` files.
  Weights are split: `checkpoints/nose_detector.onnx` is tracked, while the `.pth` backbones and `best.onnx` are
  `weights-v2` release assets. Never commit a `.pth` or `best.onnx`; if a weight changes, update the release asset
  and `checkpoints/SHA256SUMS` together.

## Checks

There is no test suite or linter configured. The CI workflow byte-compiles the sources and verifies the tracked
model artefacts, which you can reproduce with:

```bash
python -m compileall -q vidog_pure_cosine_similarity vidog_train_model
```

If you change matching behaviour, include the `eval_dataset.py` numbers (Rank-1, EER) before and after in the pull
request description.

## Commit messages

Use an imperative subject line (`Add body-only gate to pure-cosine matcher`) and explain *why* in the body when the
change is not self-evident.
