# Model weights

The 1024-d backbones are 86 MB each, so every clone was paying ~200 MB for
them. They are now assets on the
[`weights-v2` release](https://github.com/v1b0dh/animalnoseprints/releases/tag/weights-v2),
with their checksums pinned in [`SHA256SUMS`](SHA256SUMS).

## Files

| File | Size | In git? | SHA-256 (short) | What it is |
|---|---|---|---|---|
| `nose_detector.onnx` | 12 MB | **yes** | `3361a35c…` | YOLOv8n nose detector loaded by `nose_detector.py` via `cv2.dnn`. Required by both apps and the API. |
| `teacher_best.pth` | 86 MB | release | `c02f6ef2…` | 1024-d TinyViT-21M + MagFace backbone. **Production default**: preferred by both apps and `api.py`. |
| `dnnet_v3_best.pth` | 86 MB | release | `701e4c71…` | Same architecture, separate training run; used only as the fallback when `teacher_best.pth` is absent. |
| `best.onnx` | 12 MB | release | `4e852c4b…` | Raw YOLO export from the detector training run. **No code loads it** — `nose_detector.onnx` is the shipped detector. |

`teacher_best.pth` and `dnnet_v3_best.pth` share the `DNNetV3` architecture and
embedding dimension but are not the same weights: both apps prefer the former
and fall back to the latter so an older download still starts. Loading either
is a hard lock at 1024 dimensions — the apps refuse to run rather than
silently mismatch a 576-d feature vector.

`best.onnx` and `nose_detector.onnx` are **not interchangeable**. Both decode as
`(1, 5, 8400)` (4 box coordinates + 1 nose class over 8400 anchors), but they
are exports of different training runs — on a fixed synthetic frame their
outputs differ by up to 240 coordinate units (`python scripts/check_detector.py
--compare checkpoints/best.onnx`). Only `nose_detector.onnx` is wired into the
apps.

## Fetching the released weights

```bash
python scripts/fetch_weights.py              # download anything missing
python scripts/fetch_weights.py --check-only # verify what is on disk
```

The script downloads into this directory, verifies every file against
`SHA256SUMS`, deletes corrupt downloads and exits non-zero on failure. Plain
`curl` works too:

```bash
mkdir -p checkpoints && cd checkpoints
curl -LO https://github.com/v1b0dh/animalnoseprints/releases/download/weights-v2/teacher_best.pth
curl -LO https://github.com/v1b0dh/animalnoseprints/releases/download/weights-v2/dnnet_v3_best.pth
sha256sum -c SHA256SUMS --ignore-missing
```

You only need `teacher_best.pth` to run an app or the API; the other two are
needed for training/evaluation work or for the raw detector export.

## Integrity

- `SHA256SUMS` is the single source of truth and is verified in CI.
- The test suite checks that every checkpoint present on disk matches the
  manifest, and that the manifest's release tag matches `scripts/fetch_weights.py`.
- To refresh the manifest after replacing a weight:
  `(cd checkpoints && sha256sum teacher_best.pth dnnet_v3_best.pth best.onnx nose_detector.onnx)`.

Weights are covered by the repository's [MIT license](../LICENSE); training
datasets are not distributed.
