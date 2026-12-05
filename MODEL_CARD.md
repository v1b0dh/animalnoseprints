# Model card — DogID nose-print recognition

| | |
|---|---|
| **Model** | `DNNetV3` teacher: TinyViT-21M backbone (`tiny_vit_21m_224`) + 576→1024-d embedding head, MagFace fine-tune |
| **Detector** | YOLOv8n nose detector exported to ONNX (640 px, opset 12, static shapes) |
| **Task** | Open-set identification and verification of individual **dogs** from nose crops; optional full-body stream |
| **Inputs** | RGB image or video frame. Nose crops are detector boxes padded by 18%, resized to 224×224, LAB-CLAHE, ImageNet normalisation |
| **Outputs** | 1024-d L2-normalised embeddings; the matcher converts them into per-dog cosine scores and a `MATCH` / `LOW_CONFIDENCE` / `UNKNOWN` verdict |
| **Weights** | `teacher_best.pth` (default), `dnnet_v3_best.pth` (fallback), `nose_detector.onnx` (tracked), `best.onnx` (raw export, unused by code) |
| **Integrity** | SHA-256 for every file in [`checkpoints/SHA256SUMS`](checkpoints/SHA256SUMS); verified by `scripts/fetch_weights.py` and CI |
| **License** | MIT (code and weights). Training data is **not** distributed |
| **Owner / contact** | Repository owner, via GitHub issues |

## Intended use

**In scope**

- Identifying a dog from a photo or video clip against a gallery you enrolled yourself.
- Research and coursework on animal biometrics, metric learning and few-shot enrolment.
- Access control, kennel or shelter record-keeping, and reuniting lost pets — **with human review** of every result.
- Offline/on-premises deployment: everything runs against a local `data/gallery_v2/` folder with no network calls.

**Out of scope**

- **Human** identification, or any use on people. The weights and thresholds are animal-specific.
- Law-enforcement, insurance, immigration or any decision with legal consequence.
- Liveness or anti-spoofing: a printed photo of a nose will produce a valid-looking embedding.
- Wild or unconstrained population counts, or matching pets you do not have permission to photograph.
- Any workflow where a wrong match is unacceptable and no human checks the top-5 list.

## Architecture and preprocessing

1. **Detection** — `nose_detector.onnx` is loaded through OpenCV DNN (`cv2.dnn`), input 640×640, confidence 0.60, YOLOv8 output `(1, 5, 8400)` decoded as 4 box coordinates + 1 nose class. If the detector is missing, a centre crop is used and quality drops.
2. **Crop** — best box padded by 18% of its size, clipped to the frame.
3. **Preprocessing** — CLAHE (clip 3.0, 8×8 tiles) applied to the L channel in LAB space only, so chrominance is untouched; Laplacian variance is kept as a sharpness/quality score.
4. **Embedding** — TinyViT-21M features (576-d) → Linear 1024 → BatchNorm → SiLU → Dropout 0.10 → Linear 1024 → BatchNorm → L2 normalise.
5. **Training objective** — MagFace (adaptive margin from feature norm, scale 64, margin 0.45–0.80, λ 35) with a quality term that down-weights blurry samples.

## Training data

| Property | Value |
|---|---|
| Dataset used for the shipped checkpoint | `datasets/annotateddataset3k` (local, **not in git**) |
| Layout | `<identity>/<image>.jpg`, folder-per-dog |
| Folders with images | 249 |
| Images | 2,885 |
| Identities after the evaluator's `master_data_*` merge | 170 |
| Images per dog | mean 11.6, min 2, max 207 (long-tailed) |
| Content | Dog nose crops, animal-only; no human data |
| Split | No identity-disjoint split is stored in the repository |
| Provenance recorded in the repo | **No** — see the gap below |
| Detector training data | Public Roboflow dog-nose detection datasets, per [`docs/NOSE_DETECTOR_TRAINING_GUIDE.md`](docs/NOSE_DETECTOR_TRAINING_GUIDE.md) |
| Training recipe | [`docs/BIOMETRIC_BACKBONE_TRAINING_GUIDE.md`](docs/BIOMETRIC_BACKBONE_TRAINING_GUIDE.md), implemented in `scripts/train_backbone.py` |

Recount the corpus you evaluate on:

```bash
python - <<'PY'
import os
root = "datasets/annotateddataset3k"
exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
counts = {d: sum(f.lower().endswith(exts) for f in os.listdir(os.path.join(root, d)))
          for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}
counts = {k: v for k, v in counts.items() if v}
print(len(counts), "identities,", sum(counts.values()), "images,", round(sum(counts.values())/len(counts), 1), "mean/dog")
PY
```

**Provenance gap (should be filled in).** The repository does not record where `annotateddataset3k` came from, who captured it, under what consent, or under which licence — the folder was never committed. Anyone reusing these weights should treat the training corpus as *undocumented* until the source, owner consent, capture conditions and licence are written down here.

## Evaluation

Everything below was produced with the scripts in this repository on the local corpus. The commands are exact; the numbers are copied from the run output.

### Protocol

`eval_dataset.py` registers all images of a dog except the probe, then ranks every dog by max-cosine against the probe's embedding.

- **Hold-out** (`--test-mode single --test-idx last`): one probe per dog (the last image), everything else in the gallery.
- **Leave-one-out** (`--test-mode leave-one-out`): every image takes a turn as the probe, 2,885 queries.
- **max vs avg**: `--match-strategy max` takes the best frame per dog (the shipped behaviour); `avg` averages frame similarities.

### Commands

```bash
# Hold-out, max-cosine (shipped matching behaviour)
python vidog_pure_cosine_similarity/scripts/eval_dataset.py \
  --dataset datasets/annotateddataset3k \
  --checkpoint checkpoints/teacher_best.pth \
  --detector checkpoints/nose_detector.onnx \
  --test-mode single --test-idx last --seed 42 --match-strategy max

# Hold-out, mean-cosine
python vidog_pure_cosine_similarity/scripts/eval_dataset.py \
  --dataset datasets/annotateddataset3k \
  --checkpoint checkpoints/teacher_best.pth \
  --detector checkpoints/nose_detector.onnx \
  --test-mode single --test-idx last --seed 42 --match-strategy avg

# Full leave-one-out
python vidog_pure_cosine_similarity/scripts/eval_dataset.py \
  --dataset datasets/annotateddataset3k \
  --checkpoint checkpoints/teacher_best.pth \
  --detector checkpoints/nose_detector.onnx \
  --test-mode leave-one-out --seed 42 --match-strategy max
```

Add `--cache-dir /tmp/dogid-eval-cache` to reuse embeddings between runs; the numbers are unaffected.

### Measured results

| Protocol | Queries | Gallery images | Rank-1 | Rank-5 | mAP | EER |
|---|---:|---:|---:|---:|---:|---:|
| Hold-out, max-cosine | 170 | 2,715 | **69.41%** | 82.35% | 75.69% | 13.66% |
| Hold-out, avg-cosine | 170 | 2,715 | 68.24% | 81.76% | 75.13% | 13.66% |
| Leave-one-out, max-cosine | 2,885 | 2,885 × 169 dogs | **83.60%** | 95.49% | 88.85% | 12.86% |

Similarity distributions:

| Protocol | Genuine μ ± σ (n) | Impostor μ ± σ (n) |
|---|---|---|
| Hold-out | +0.494 ± 0.261 (2,715) | +0.020 ± 0.167 (458,835) |
| Leave-one-out | +0.467 ± 0.233 (113,290) | +0.003 ± 0.165 (4,046,880) |

Leave-one-out equal-error rate sits at **12.84%**, at a threshold of **+0.19** (FAR 12.83% / FRR 12.86%).

### Operating points of the shipped thresholds

Single-image genuine/impostor pairs from the leave-one-out embeddings (the app's gallery holds up to 45 frames per dog, so live max-scores run higher than this single-pair view):

| Gate | Role | TAR | FAR |
|---|---|---:|---:|
| 0.68 | open-set reject below this | 19.64% | 0.026% |
| 0.78 | `MATCH` (nose / fused) | 8.99% | 0.006% |
| 0.82 | `MATCH` body-only | 5.93% | 0.002% |

The gates are deliberately conservative: they sit in the far tail of the genuine distribution, so expect `LOW_CONFIDENCE` rather than `MATCH` on marginal images. Rank-1 retrieval above is unaffected by the gates, because ranking is relative.

### Environment

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 Ti, 4 GB |
| Python | 3.12.3 |
| PyTorch | 2.15.0+cu132 |
| timm | 1.0.31 |
| OpenCV | 5.1.0 |
| NumPy | 2.5.5 |
| Seeds | `--seed 42` (fixed split; embedding extraction is deterministic) |

Re-running the same commands reproduced the table exactly (69.41 / 82.35 / 75.69 / 13.66 and 83.60 / 95.49 / 88.85 / 12.86).

### Correction to the earlier 80.43% claim

`docs/TRAIN_MODEL_WORKFLOW.md` previously stated *"pre-trained offline on 170 dog nose identities (annotateddataset3k, 80.43% Val Rank-1)"*. That figure came from a training-time validation pass; no command, split or checkpoint state was stored with it, so it could not be reproduced. It has been replaced by the measured, reproducible numbers above (69.41% hold-out / 83.60% leave-one-out).

The training guide's ">99.0% Rank-1" is a **target** for a from-scratch training run on a larger corpus, not a measurement of the shipped weights.

### What these numbers do and do not mean

- **In-domain only.** The shipped checkpoint was fine-tuned on this corpus (per [`docs/BIOMETRIC_BACKBONE_TRAINING_GUIDE.md`](docs/BIOMETRIC_BACKBONE_TRAINING_GUIDE.md)). The evaluator holds out images, **not identities**, so the same dogs appear in training. These numbers measure retrieval on seen identities, not generalisation to new dogs. No identity-disjoint benchmark is included in the repository.
- **Small, long-tailed corpus.** 170 identities, 2 images minimum, one dog with 207.
- **One probe per dog** in the hold-out protocol; leave-one-out mitigates this.
- **No cross-dataset or cross-camera test**, no night/low-light protocol, and no liveness/spoof evaluation.
- The body stream and the 60/40 hybrid classifier of the `vidog_train_model` variant are **not** covered by these numbers.

## Limitations

- **Matching performance is not uniform across dogs.** Dense, high-contrast nose patterns and evenly lit photos work best; dark, uniformly pigmented, wet, dirty or motion-blurred noses degrade sharply. The long tail in images-per-dog compounds this.
- **The shipped thresholds are conservative** (see the operating-point table): on marginal photos the system answers `LOW_CONFIDENCE` or `UNKNOWN` even when the correct dog is ranked first. Tune the thresholds for your gallery, camera and tolerance — the leave-one-out equal-error threshold is near 0.19, far from the 0.78 default.
- **Aggregation matters**: `max` beats `avg` on this corpus (69.41% vs 68.24% Rank-1). Multi-frame enrolment with diversity selection is what the apps rely on.
- **Detector dependence.** If `nose_detector.onnx` is absent the code silently falls back to centre crops; accuracy drops and no warning is surfaced at match time.
- **No spoof resistance.** Screenshots, prints and photos of screens are accepted.
- **Gallery safety is the operator's job.** Plain files, no encryption, no per-record authentication. See *Privacy & Ethical Use* in the [README](README.md#privacy--ethical-use).
- **Distillation student** (`StudentDNNet`, 512-d) is implemented in `det5.py` but untrained and unwired; do not assume teacher-level accuracy from it.

## Maintenance

- Re-run the three commands above after any weight change; update the table and `checkpoints/SHA256SUMS` together.
- `pytest -q` and `python scripts/check_detector.py` guard the decoding/manifest contract but not accuracy — a regression in retrieval quality is only visible through this evaluation.
- Keep new evaluation corpora out of git; publish their checksums and provenance here instead.
