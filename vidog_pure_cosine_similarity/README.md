# DogID V2 — Pure Cosine (+ REST API)

Video enrollment with no classifier: extract sharp, diverse frames from a nose video and/or a full-body
video, embed them with `DNNetV3`, and identify with `PureCosineMatcher` (80% nose / 20% body, open-set
cosine gate). See the [root README](../README.md) for the full architecture, thresholds and training guide.

## Run

```bash
cd vidog_pure_cosine_similarity
pip install -r ../requirements.txt
streamlit run app.py --server.port 8502
```

## REST API

Requires the optional extras from `requirements-api.txt` (not in `requirements.txt`):

```bash
pip install -r ../requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

`POST /api/v1/register` (`case_id` + `nose_video`/`body_video`) and `POST /api/v1/identify` (one photo).
Full contracts: [`../docs/HANDOFF.md`](../docs/HANDOFF.md).

## Layout

```text
vidog_pure_cosine_similarity/
├── app.py                  Streamlit UI (nose + body video registration, identification)
├── api.py                  FastAPI service (/health, /api/v1/register, /api/v1/identify)
├── matcher.py              PureCosineMatcher (80/20 nose-body, no classifier)
├── video_engine.py         Frame sampling + Laplacian blur filter + diversity selection
├── classifier_head.py      Copy of the logistic head; not used by this variant
├── det5.py                 DNNetV3, MagFaceLoss, CLAHEPipeline, StudentDNNet, DistillationLoss
├── nose_detector.py        YOLOv8 ONNX detector (center-crop fallback)
├── data/gallery_v2/        Gallery (git-ignored, created at runtime)
└── scripts/
    ├── train_backbone.py   MagFace fine-tuning of DNNetV3 -> ../checkpoints/*.pth
    ├── eval_dataset.py     Held-out probe evaluation on a dog_id/img.jpg dataset
    └── eval_gallery.py     Leave-one-out evaluation of a legacy .npy gallery
```

Model weights are shared with the other variant from [`../checkpoints/`](../checkpoints/). Only `nose_detector.onnx` is tracked; fetch the released `.pth` backbones with `python scripts/fetch_weights.py` from the repository root (see [`../checkpoints/README.md`](../checkpoints/README.md)). Script defaults expect
a `bigdataset3000` dataset, so pass `--dataset` (and `--checkpoint`/`--detector` if you train elsewhere) explicitly. `eval_gallery.py` reads per-frame `.npy`
galleries only, so it does not evaluate the `.npz` files this app writes — use `eval_dataset.py` instead.
