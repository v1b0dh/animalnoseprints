# DogID — Canine Nose-Print Biometrics#####

[![CI](https://github.com/v1b0dh/animalnoseprints/actions/workflows/ci.yml/badge.svg)](https://github.com/v1b0dh/animalnoseprints/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20service-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![OpenCV DNN](https://img.shields.io/badge/OpenCV-DNN-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![GitHub stars](https://img.shields.io/github/stars/v1b0dh/animalnoseprints?logo=github)](https://github.com/v1b0dh/animalnoseprints/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/v1b0dh/animalnoseprints)](https://github.com/v1b0dh/animalnoseprints/commits/main)

**DogID** is a dog nose biometric recognition system. Analogous to fingerprint or facial recognition for humans, DogID uses a dog's **dermal nose ridge print** as a unique identifier. Each dog's nose exhibits an immutable pattern of ridges, pores, and channels.

Nose images are embedded into a high-dimensional vector space by combining an **integrated YOLOv8 nose detector**, a **Vision Transformer backbone (TinyViT-21M)**, a **LAB-CLAHE micro-texture enhancement pipeline**, and a **dual-stream matcher** (Open-Set Cosine Gate, optionally fused with a Few-Shot Linear Classifier). Enrollment is video-based and entirely file-system backed — no database server.

| Variant | Enrollment input | Matcher | Also ships |
| :-- | :-- | :-- | :-- |
| **Pure cosine** — `vidog_pure_cosine_similarity/` | Separate nose and body videos | `PureCosineMatcher`: 80/20 nose-body cosine + open-set gate | FastAPI REST service |
| **Hybrid** — `vidog_train_model/` | One video, auto-split into nose/body | Cosine gate + few-shot linear head (60/40 fusion) | Self-refitting gallery |

## Table of Contents

- [Key features](#key-features)
- [Requirements](#requirements)
- [Project structure](#project-structure)
- [How to run locally](#how-to-run-locally)
- [Architecture & decision pipeline](#architecture--decision-pipeline)
- [Evaluation & training](#evaluation--training)
- [Training guides](#training-guides)
- [Model card & measured results](#model-card--measured-results)
- [Model deployment](#model-deployment)
- [Key model components](#key-model-components)
- [Gallery storage](#gallery-storage)
- [Parameters & thresholds](#parameters--thresholds)
- [Contributing](#contributing)
- [Privacy & ethical use](#privacy--ethical-use)
- [License](#license)

---

## Key Features

- **Integrated YOLOv8 Nose Detector:** Automatically locates and crops dog noses from unconstrained photos and video frames (`checkpoints/nose_detector.onnx`), with a center-crop fallback when no model is available.
- **Two Application Workflows (both video-based):**
  - **Pure Cosine (`vidog_pure_cosine_similarity/app.py`):** Separate nose/body video registration + `PureCosineMatcher` (80% nose / 20% body, no classifier retraining). The same folder ships the **FastAPI service** (`api.py`).
  - **Hybrid Classifier (`vidog_train_model/app.py`):** Single-video auto-split registration + 2-Stage Hybrid matching (Open-Set Cosine Gate + Fast Linear Boundary Classifier refit on every registration).
- **Dual-Stream Biometrics:** Nose embeddings carry 80% of the score and a full-body stream 20% when both are enrolled; inside the nose stream, per-frame face vectors are blended 85% nose / 15% face when they exist.
- **Advanced Preprocessing (LAB-CLAHE):** Luminance-only histogram equalization in LAB color space to pop micro-texture ridge patterns regardless of lighting or coat pigmentation.
- **Quality-Aware Metric Learning (MagFace):** Dynamic margin and regularization loss coupling sample sharpness with feature magnitude ($||f||$).
- **Edge AI Ready:** Knowledge distillation classes (`StudentDNNet` MobileNetV3-Small, 512-d, `DistillationLoss`) live in `det5.py` for low-latency edge/mobile deployment. The training script in this repo only fits and saves the 1024-d teacher (`teacher_best.pth`).
- **Zero Database Server:** Plain folder-based storage on disk (`data/gallery_v2/`), completely portable and version-controllable. Gallery contents are generated at runtime and git-ignored; the model checkpoints are versioned.

---

## Requirements

### System Requirements

- **Python:** 3.10+ (developed on 3.14)
- **PyTorch:** 2.1+ (CPU or CUDA 12.1+)
- **Platform:** Windows, macOS, or Linux

### Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

**Contents of `requirements.txt`:**

| Category | Package | Version |
|---|---|---|
| Core ML | `torch` | >=2.1,<3 |
| Core ML | `torchvision` | >=0.16,<1 |
| Core ML | `timm` | >=0.9,<2 |
| Image Processing | `Pillow` | >=10,<13 |
| Image/Video | `opencv-python` | >=4.8,<5 |
| Numerical | `numpy` | >=1.24,<3 |
| Data | `pandas` | >=2,<4 |
| Web App | `streamlit` | >=1.35,<2 |
| ML (few-shot classifier) | `scikit-learn` | >=1.3,<2 |

Upper bounds guard against a new major release changing behaviour silently. Nose detection runs through
OpenCV DNN (`cv2.dnn`), so no separate ONNX runtime is required.

### GPU Support (Optional)

For CUDA GPU acceleration, replace the default torch install:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Additional Requirements

- **Model weights:** `checkpoints/nose_detector.onnx` (~12 MB) is tracked in git. The 1024-d backbones
  (`teacher_best.pth`, `dnnet_v3_best.pth`, 86 MB each) and the raw `best.onnx` export are published on the
  [`weights-v2` release](https://github.com/v1b0dh/animalnoseprints/releases/tag/weights-v2) to keep clones
  small. Fetch and verify them once per clone:
  ```bash
  python scripts/fetch_weights.py        # downloads + verifies SHA-256, adds a .part file until complete
  ```
  Every app hard-locks to the teacher weights and refuses to start without them. Which file does what (and
  why `best.onnx` is not interchangeable with `nose_detector.onnx`) is documented in
  [`checkpoints/README.md`](checkpoints/README.md).
- **FastAPI + Uvicorn** (only needed for the HTTP service in `vidog_pure_cosine_similarity/api.py`):
  ```bash
  pip install -r requirements-api.txt     # installs requirements.txt too
  ```

---

## Project Structure

```text
animalnoseprints/
├── vidog_pure_cosine_similarity/             # V2: Dual-video registration + pure cosine + REST API
│   ├── app.py                                  # Streamlit app (nose + body video registration, identification)
│   ├── api.py                                  # FastAPI service: /health, /api/v1/register, /api/v1/identify
│   ├── matcher.py                              # PureCosineMatcher (80% nose / 20% body, no classifier)
│   ├── video_engine.py                         # Frame sampling, Laplacian blur filter, diversity selection
│   ├── classifier_head.py                      # Copy of the logistic head (not used by this variant)
│   ├── det5.py                                 # DNNetV3, MagFaceLoss, CLAHEPipeline, StudentDNNet, DistillationLoss
│   ├── nose_detector.py                        # YOLOv8 ONNX nose detector loader & inference
│   ├── README.md
│   ├── data/gallery_v2/                        # Gallery (git-ignored, created at runtime)
│   └── scripts/
│       ├── train_backbone.py                   # MagFace fine-tuning of DNNetV3 -> checkpoints/*.pth
│       ├── eval_gallery.py                     # Leave-one-out eval of a legacy .npy gallery
│       └── eval_dataset.py                     # Dataset eval (single / leave-one-out modes)
│
├── vidog_train_model/                        # V2: Single-video auto-split + hybrid classifier
│   ├── app.py                                  # Streamlit app (single video -> auto nose/body split)
│   ├── matcher.py                              # HybridBiometricMatcher (cosine gate + linear head fusion)
│   ├── classifier_head.py                      # FastLinearClassifier (sklearn LogisticRegression)
│   ├── video_engine.py                         # Adds process_video_auto() for single-video auto-split
│   ├── det5.py                                 # Shared biometric backbone / preprocessing
│   ├── nose_detector.py                        # Shared YOLOv8 ONNX detector
│   ├── README.md
│   └── data/gallery_v2/                        # Gallery + _model/ classifier weights (git-ignored, runtime)
│
├── checkpoints/                                # Shared weights: detector tracked, backbones released
│   ├── nose_detector.onnx                      # YOLOv8 nose detector (tracked, ~12 MB)
│   ├── SHA256SUMS                              # Checksums for every weight (CI + fetch script verify)
│   ├── README.md                               # Provenance, production defaults, fetch instructions
│   ├── teacher_best.pth                        # downloaded — 1024-d backbone, production default
│   ├── dnnet_v3_best.pth                       # downloaded — fallback backbone
│   └── best.onnx                               # downloaded — raw YOLO export (no code loads it)
│
├── docs/
│   ├── HANDOFF.md                              # REST API handoff guide (register/identify + Express example)
│   ├── FULL_SYSTEM_WORKFLOW.md                 # End-to-end system walkthrough
│   ├── TRAIN_MODEL_WORKFLOW.md                 # Hybrid-classifier variant walkthrough
│   ├── NOSE_DETECTOR_TRAINING_GUIDE.md         # YOLOv8 nose detector training guide
│   └── BIOMETRIC_BACKBONE_TRAINING_GUIDE.md    # TinyViT + MagFace fine-tuning guide
│
├── scripts/
│   ├── fetch_weights.py                        # Download + SHA-256 verify the released checkpoints
│   └── check_detector.py                       # ONNX detector contract check (loads like the apps do)
│
├── tests/                                      # pytest: matcher rules, manifest, paths, YOLO decoding
│
├── .github/copilot-instructions.md             # Repository conventions
├── CONTRIBUTING.md
├── MODEL_CARD.md                               # Provenance, measured results, limitations
├── LICENSE                                     # MIT
├── .editorconfig
├── .gitignore
├── requirements.txt
├── requirements-api.txt
├── requirements-dev.txt
└── README.md
```

> **Note:** `det5.py` and `nose_detector.py` are **copied**, not imported across folders — each app imports its local copy. `vidog_pure_cosine_similarity/app.py` also prepends a non-existent `../app` path to `sys.path`, which is harmless. Always run an app from its own directory.

---

## How to Run Locally

### 1. Install Dependencies

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_weights.py            # 1024-d backbone (~86 MB, SHA-256 verified)
```

*For CUDA GPU support, install PyTorch matching your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/). Install `fastapi uvicorn` separately if you want the REST API.*

### 2. Launch an Application

Both variants must be started from their own directory so local imports and gallery paths resolve:

#### Pure Cosine — Separate Nose + Body Videos

```bash
cd vidog_pure_cosine_similarity && streamlit run app.py --server.port 8502
```

Register a dog by uploading a nose video and/or a full-body video — the engine extracts up to 45 sharp, diverse frames per stream, computes embeddings, and identifies with `PureCosineMatcher` (80% nose / 20% body). No classifier is fitted.

#### REST API — same engine, HTTP interface

```bash
cd vidog_pure_cosine_similarity
uvicorn api:app --host 127.0.0.1 --port 8000     # use 0.0.0.0 on a server
curl http://localhost:8000/health                # {"status":"ok"}
```

- `POST /api/v1/register` — `multipart/form-data`: `case_id` (required) + `nose_video` and/or `body_video` (or a `videos` list with `nose`/`body` in the filenames).
- `POST /api/v1/identify` — `multipart/form-data`: one query photo as `image`, `photo` or `file`. Returns `MATCH` / `LOW_CONFIDENCE` / `UNKNOWN` plus the top 5 candidates.
- Env vars: `MAX_VIDEO_BYTES` (default 150 MB), `MAX_IMAGE_BYTES` (default 15 MB), `ALLOWED_ORIGINS` (comma-separated CORS list, defaults to localhost:3000/5000).
- Full request/response contract and an Express integration example: [`docs/HANDOFF.md`](docs/HANDOFF.md).

#### Train Model — Single Video + Fast Linear Boundary Classifier

```bash
cd vidog_train_model && streamlit run app.py --server.port 8503
```

Upload one video clip — it is auto-split into nose and body frames, embeddings are saved, and the few-shot logistic-regression head is refit over the whole gallery. Identification runs the 2-stage hybrid matcher (cosine gate, then 60% cosine + 40% classifier).

---

## Architecture & Decision Pipeline

```
════════════════════════════════════════════════════════════════════════════════════
                     REGISTRATION WORKFLOW (VIDEO)
════════════════════════════════════════════════════════════════════════════════════
 [ Nose video + Body video ]  (pure-cosine / API)
        or
 [ Single dog video ]        (train-model: auto nose/body split)
         │
         ▼
 [ Frame Extractor ] ──▶ Sample at ~4 FPS
         │
         ▼
 [ Laplacian Sharpness Filter ] ──▶ Discard blurred / poorly exposed frames
         │                          (nose ≥ 65, body ≥ 35)
         ▼
 [ Temporal Diversity Clusterer ] ──▶ Keep up to 45 distinct, sharp frames
         │
         ▼
 [ YOLOv8 Nose Detector ] ──▶ Auto-crop nose bounding box (nose_detector.onnx)
         │
         ▼
 [ Feature Extraction Pipeline ]
    ├── Nose stream:  LAB-CLAHE crop      ──▶ 1024-d nose vector
    ├── Face stream:  full-frame same frame ──▶ 1024-d face vector (85/15 inside nose stream)
    └── Body stream:  full-frame body frames ──▶ 1024-d body vector (20% weight)
         │
         ▼
 [ Gallery store ]
    ├── <dog>/nose_vectors.npz   (nose_vectors + face_vectors)
    ├── <dog>/body_vectors.npz
    └── <dog>/meta.json
         │
         ▼
 [ train-model only: refit FastLinearClassifier ] ──▶ data/gallery_v2/_model/
                                                      classifier_weights.npz + class_map.json
```

```
════════════════════════════════════════════════════════════════════════════════════
                        IDENTIFICATION WORKFLOW (PHOTO)
════════════════════════════════════════════════════════════════════════════════════
 [ Query Photo (JPG/PNG) ]
         │
         ▼
 [ YOLOv8 nose detection ] ──▶ if YOLO confidence ≥ 0.40: nose + face embeddings
         │                     else: body/whole-image embedding only
         ▼
 [ Per-dog best-frame cosine similarity ]
    ├── Both streams present:  Score = 0.80 * Nose + 0.20 * Body
    ├── Nose only:             Score = Nose          (inside nose: 0.85 nose + 0.15 face)
    └── Body only:             Score = Body          (stricter acceptance: 0.82)
         │
         ▼
 [ Stage 1: Open-Set Cosine Gate ]  ──▶ Max score < 0.68 ⇒ "Unknown Dog" (both V2 matchers)
         │
         ▼
 [ Stage 2: Fast Linear Boundary Classifier ]  (vidog_train_model only)
    └── Hybrid = 0.60 * Cosine + 0.40 * Classifier_Probability
         │
         ▼
 [ Verdict ]
    ├── >= 0.78 (0.82 body-only)  ──▶ MATCH
    └── 0.68 – threshold          ──▶ LOW_CONFIDENCE
```

---

## Evaluation & Training

Unit tests cover the matcher decision rules, checkpoint integrity, path resolution and YOLO output
decoding:

```bash
pip install -r requirements-dev.txt
pytest -q
python scripts/check_detector.py             # shipped ONNX loads and matches the app contract
```

Retrieval quality is evaluated with the scripts under `vidog_pure_cosine_similarity/scripts/`. Use `--help`
for the authoritative arguments — several defaults are stale local paths, so pass `--checkpoint` and
`--detector` explicitly.

### Dataset evaluation (held-out probe per dog)

Run from the repository root so the variant's modules import correctly:

```bash
python vidog_pure_cosine_similarity/scripts/eval_dataset.py \
  --dataset /path/to/dataset \
  --checkpoint checkpoints/teacher_best.pth \
  --detector checkpoints/nose_detector.onnx \
  --test-mode leave-one-out --max-dogs 20
```

The dataset must be `dog_id/img.jpg` folders. `--test-mode single` holds out one image per dog (`--test-idx last|first|random|<int>`), `leave-one-out` round-robins every image. Reports **Rank-1**, **Rank-5**, **mAP**, **EER**, and genuine/impostor similarity statistics; `--match-strategy avg` switches from ensemble max-cosine to mean-cosine.

### Gallery evaluation (legacy `.npy` galleries only)

```bash
cd vidog_pure_cosine_similarity
python scripts/eval_gallery.py --gallery data/gallery \
  --reembed ../checkpoints/teacher_best.pth
```

Walks `data/gallery/<dog>/<idx>.npy`, treats every embedding as a query against the rest of the gallery, and reports Rank-1/Rank-5/mAP/EER. This script reads per-frame `.npy` files (the V1-style layout), not the `.npz` bundles written by the apps, so V2 `gallery_v2` enrollments are not covered by it — use `eval_dataset.py` for V2-era models. `--reembed` recomputes embeddings from the stored thumbnails with a given checkpoint.

### Backbone fine-tuning

```bash
python vidog_pure_cosine_similarity/scripts/train_backbone.py \
  --dataset /path/to/dataset --epochs 15 --batch-size 16 --seed 42 \
  --output-dir checkpoints \
  --cache-crops /path/to/crop_cache
```

The trainer crops noses with the shared `checkpoints/nose_detector.onnx` (falling back to whole images if it is missing), pre-crops to `--cache-crops`, fine-tunes `DNNetV3` with MagFace loss, validates Rank-1 after each epoch, and writes `dnnet_v3_best.pth` and `teacher_best.pth` into `--output-dir`. Use `--freeze-backbone` for head-only training.

---

## Model Card & Measured Results

[`MODEL_CARD.md`](MODEL_CARD.md) documents training-data provenance, intended use, out-of-scope uses, limitations and the SHA-256 of every weight. Its numbers are produced by `eval_dataset.py` on the local `annotateddataset3k` corpus (170 identities, 2,885 images), not asserted:

| Protocol | Queries | Rank-1 | Rank-5 | mAP | EER |
|---|---:|---:|---:|---:|---:|
| Hold-out, max-cosine (shipped matching) | 170 | 69.41% | 82.35% | 75.69% | 13.66% |
| Hold-out, avg-cosine | 170 | 68.24% | 81.76% | 75.13% | 13.66% |
| Leave-one-out, max-cosine | 2,885 | 83.60% | 95.49% | 88.85% | 12.86% |

These are **in-domain** numbers: the evaluator holds out images, not identities, so they measure retrieval on dogs seen during fine-tuning rather than generalisation. The card also records the measured TAR/FAR at the shipped 0.68 / 0.78 / 0.82 gates and why they are conservative. Reproduce them with the exact commands in [MODEL_CARD.md](MODEL_CARD.md#commands); the earlier "80.43% Val Rank-1" figure in `docs/TRAIN_MODEL_WORKFLOW.md` was a training-time validation number with no stored split or command and has been replaced.

---

## Training Guides

Complete step-by-step guides for training models in free Kaggle / Colab GPU environments:

1. **[YOLOv8 Dog Nose Detector Training Guide](docs/NOSE_DETECTOR_TRAINING_GUIDE.md):**
   - Dataset sourcing from Roboflow Universe.
   - Merging, standardizing, and remapping annotations to class `0: dog_nose`.
   - Training and exporting to `checkpoints/nose_detector.onnx`.

2. **[Biometric Backbone MagFace Fine-Tuning Guide](docs/BIOMETRIC_BACKBONE_TRAINING_GUIDE.md):**
   - Dataset formatting (`dog_id/img.jpg`).
   - One-click script to train `TinyViT-21M` with `MagFaceLoss` for metric separation.
   - Targeting high Rank-1 on a from-scratch run; measured results for the shipped weights are in [MODEL_CARD.md](MODEL_CARD.md), not in this guide.

---

## Model Deployment

Teacher-student distillation classes are implemented in `det5.py` (present in both variants):
- **Teacher Model:** `DNNetV3` — TinyViT-21M backbone, 1024-d L2-normalized embeddings. Cloud/desktop; this is what the apps and the trainer use.
- **Student Model:** `StudentDNNet` — MobileNetV3-Small backbone, 512-d L2-normalized embeddings (~8 ms CPU). On-device mobile inference.
- **Distillation Loss:** `DistillationLoss` combines Embedding MSE + KL-divergence on softened logits + Hard-label CE.

There is no batch student re-enrollment script in the repository; the matchers simply skip `*_student.npy` files when scanning a gallery, so student vectors never contaminate teacher matching.

---

## Key Model Components

| Component | File | Description |
|---|---|---|
| **DNNetV3** | `*/det5.py` | Teacher model: TinyViT-21M backbone + 1024-d embedding head with BN→SiLU→Dropout |
| **MagFaceLoss** | `*/det5.py` | Quality-aware margin loss with adaptive margins based on feature norm ‖f‖ |
| **CLAHEPipeline** | `*/det5.py` | LAB color space CLAHE preprocessing with Laplacian sharpness scoring |
| **StudentDNNet / DistillationLoss** | `*/det5.py` | Mobile student (MobileNetV3-Small, 512-d) + KD losses (not wired into the apps) |
| **train_one_epoch / build_teacher / build_student** | `*/det5.py` | Training helpers used by `scripts/train_backbone.py` |
| **NoseDetector** | `*/nose_detector.py` | YOLOv8 ONNX detector (conf 0.60) with center-crop fallback |
| **VideoRegistrationEngine** | `vidog_*/video_engine.py` | Frame sampling, blur filtering, diversity selection; `process_video_auto()` only in `vidog_train_model/` |
| **PureCosineMatcher** | `vidog_pure_cosine_similarity/matcher.py` | 80/20 nose-body composite score, open-set gate, no classifier |
| **HybridBiometricMatcher** | `vidog_train_model/matcher.py` | 2-Stage matcher: cosine gate + linear-head fusion (60/40) |
| **FastLinearClassifier** | `vidog_train_model/classifier_head.py` | Few-shot LogisticRegression head persisted as `classifier_weights.npz` + `class_map.json` |
| **FastAPI service** | `vidog_pure_cosine_similarity/api.py` | `/health`, `/api/v1/register`, `/api/v1/identify` over the pure-cosine engine |

---
#.
## Gallery Storage

```text
data/gallery_v2/                      (git-ignored, created at runtime)
├── <dog_name_or_case_id>/
│   ├── nose_vectors.npz     # nose_vectors (N,1024) + face_vectors (N,1024)
│   ├── body_vectors.npz     # body_vectors (M,1024)
│   └── meta.json            # case_id/dog_name, breed, gender, age, color,
│                            # timestamps, nose/body_frames_enrolled, ...
└── _model/                  # created by the hybrid app only
    ├── classifier_weights.npz   # LogisticRegression coef/intercept (no pickle)
    └── class_map.json           # class index ↔ dog name
```

Legacy per-frame `*.npy` / `face_*.npy` embeddings are still read by both matchers; new enrollments write the `.npz` bundles atomically. The API leaves no raw video on disk — only vectors and metadata.

---

## Parameters & Thresholds

| Parameter | Value | Where |
|---|---|---|
| Nose weight (nose↔body) | 0.80 | `vidog_pure_cosine_similarity/matcher.py`, `vidog_train_model/matcher.py` |
| Body weight | 0.20 (rule `NOSE_80_BODY_20`) | both matchers |
| Nose↔face blend inside nose stream | 0.85 / 0.15 | both matchers, when face vectors exist |
| Open-set cosine gate | 0.68 | both matchers (`open_set_threshold`) |
| Match acceptance | 0.78 | both matchers (`match_acceptance_threshold`) |
| Body-only acceptance | 0.82 (stricter) | both matchers (`body_acceptance_threshold`) |
| Hybrid fusion (train-model only) | 60% cosine + 40% classifier | `vidog_train_model/matcher.py` |
| Video sampling rate | 4.0 FPS | `video_engine.py`, `api.py`, both apps |
| Nose frame min sharpness | 75.0 default; 65.0 in the apps/API | `video_engine.py` init vs app/API call |
| Body frame min sharpness | 40.0 default; 35.0 in the apps/API | `video_engine.py` init vs app/API call |
| Target enrolled frames per stream | 45 | `video_engine.py` (`target_k_frames`) |
| "Re-upload recommended" flag | 10 frames enrolled | `api.py` metadata |
| Nose detector confidence threshold | 0.60 | `nose_detector.py` |
| Nose detection trust for identification | confidence ≥ 0.40 | both apps + `api.py` |
| Target embedding dimension | 1024 (teacher) / 512 (student) | `det5.py` |
| Image input size | 224×224 | `det5.py` |
| API upload limits | 150 MB video / 15 MB image | `api.py` |

---

## Privacy & Ethical Use

This is an **animal** biometric system. Nothing here is designed for, or should be applied to, human
identification.

- **What is stored.** Enrollment writes per-animal embedding vectors (`nose_vectors.npz`,
  `body_vectors.npz`) and a small `meta.json` (name/case id, breed, gender, age, colour, timestamps) under
  `data/gallery_v2/<id>/`. The API does not keep uploaded videos; frames are processed in a temporary
  directory that is removed after enrollment. No telemetry or network calls leave the machine.
- **Deleting a record.** Remove `data/gallery_v2/<id>/` (and refit the classifier head in the hybrid app).
  Every modality for that animal is gone — there is no separate index to purge.
- **Consent and law.** Only enroll animals you have the owner's permission to photograph, and follow the
  rules that apply where you are (GDPR/DPDP-style rules cover animal-derived records held alongside owner
  details). Do not publish a gallery built from other people's pets.
- **Scores are not identities.** `LOW_CONFIDENCE` (0.68–0.78) means "possible, needs review", and 0.78 is a
  tuned operating point, not a guarantee. Performance depends on image quality, coat pattern and breed; expect
  degradation on dark, uniformly coloured, or shaggy animals. Do not use a single score for enforcement,
  insurance, or lost-pet recovery without human review.
- **Operating it safely.** Gallery data is unencrypted plain files — use full-disk/volume encryption and
  filesystem permissions. CORS defaults to localhost; put authentication in front before exposing the API
  beyond your machine, and keep upload limits (`MAX_VIDEO_BYTES`, `MAX_IMAGE_BYTES`) in place.

---

## Contributing

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first, then open an issue describing the
change before sending a pull request. Run the same checks as CI locally:

```bash
python -m compileall -q vidog_pure_cosine_similarity vidog_train_model scripts tests
pytest -q
```

## License

Released under the [MIT License](LICENSE) © 2026 Vibodh. You may use, modify and redistribute this software,
including commercially, provided the copyright notice and permission notice are retained. The model weights
distributed with this repository (the tracked detector and the `weights-v2` release assets) are covered by the
same terms; datasets used for training are not included.
