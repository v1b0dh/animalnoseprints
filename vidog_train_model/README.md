# DogID V2 — Single Video + Hybrid Classifier

One video clip is auto-split into sharp nose and body frames by `VideoRegistrationEngine.process_video_auto()`.
`HybridBiometricMatcher` then runs a 2-stage decision: an open-set cosine gate (80% nose / 20% body), followed
by a few-shot logistic-regression head fused as 60% cosine + 40% classifier. See the
[root README](../README.md) for shared architecture, thresholds and the training guide.

## Run

```bash
cd vidog_train_model
pip install -r ../requirements.txt
streamlit run app.py --server.port 8503
```

Each registration refits `FastLinearClassifier` over the whole gallery, so identification improves as dogs
are added. There are no `scripts/` or `api.py` in this variant; training and evaluation scripts live in
[`../vidog_pure_cosine_similarity/scripts/`](../vidog_pure_cosine_similarity/scripts/).

## Layout

```text
vidog_train_model/
├── app.py                  Streamlit UI (single-video registration, identification, gallery inspector)
├── matcher.py              HybridBiometricMatcher (cosine gate + linear-head fusion)
├── classifier_head.py      FastLinearClassifier (sklearn LogisticRegression)
├── video_engine.py         Frame sampling + blur filter + diversity; adds process_video_auto()
├── det5.py                 DNNetV3, MagFaceLoss, CLAHEPipeline, StudentDNNet, DistillationLoss
├── nose_detector.py        YOLOv8 ONNX detector (center-crop fallback)
└── data/gallery_v2/        Gallery (git-ignored, created at runtime)
    ├── <dog>/
    │   ├── nose_vectors.npz    nose_vectors + face_vectors
    │   ├── body_vectors.npz    body_vectors
    │   └── meta.json
    └── _model/
        ├── classifier_weights.npz
        └── class_map.json
```

Model weights are shared with the other variant from [`../checkpoints/`](../checkpoints/). Only `nose_detector.onnx` is tracked; fetch the released `.pth` backbones with `python scripts/fetch_weights.py` from the repository root (see [`../checkpoints/README.md`](../checkpoints/README.md)). The classifier is
persisted as NumPy weights plus a JSON class map (no pickle), and the apps skip `*_student.npy` files so distilled
student vectors never mix with the 1024-d teacher embeddings.
