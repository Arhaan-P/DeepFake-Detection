# Gait-Based Deepfake Detection

Detects face-swap deepfakes by verifying identity from **skeletal gait** instead of facial features. Face-swap generators composite a synthesised face through a mask confined to the facial region — the body underneath still walks the way the source person walks. Given a video and a claimed identity, the system extracts a 78-dimensional per-frame gait descriptor via MediaPipe and classifies the discrepancy between the observed sequence and the claimed identity's enrolled signature, using a difference-based temporal convolutional verification network.

This README covers running the code.

## Key Idea

A face swap changes whom a video appears to show, but not the body in it. If the claimed person has enrolled walking footage, the body in a video can be checked against that claim. The verdict is **identity inconsistency**, not proof of synthesis: the method needs enrolment and a visible full body, cannot flag a synthetic person who makes no claim, and cannot tell a swap apart from a real person who is simply not the claimed identity.

The short version of our findings: skeletal pose is a **usable but weak** identity-consistency cue, not a general deepfake detector.

## Results

GaitDeepfake-13: 13 subjects, 66 original walking recordings. Evaluation is leave-one-subject-out; each recording is claimed against all 13 identities (858 trials: 66 genuine, 792 impostor). A reference averages one frontal and one side recording of the claimed identity and never includes the probe or any augmented clip.

| Metric | Value |
| ------ | ----- |
| ROC-AUC | **79.1%** (subject-bootstrap 95% CI 72.2–85.1) |
| EER | 28.9% |
| FAR / FRR at thresholds fixed on training subjects (equal-error point) | 28.8% / 29.3% |
| FAR / FRR at thresholds fixed on training subjects (5% FAR point) | 4.0% / 84.3% |
| Rank-1 identification (chance 7.7%) | 25.8% |

The model should not be used to name the source of a body, and low-false-accept operation is not viable. Scores are not calibrated probabilities.

### Sensitivity to the evaluation protocol

Subject-disjoint training alone does not make verification trials independent. Under a permissive protocol, where references average every extracted copy including the probe's own, the same kind of model reaches 94.9% ROC-AUC. Each row below applies one further change to the rows above it (pooled, one or two seeds, seed noise about two points).

| Protocol | ROC-AUC (%) | EER (%) |
| -------- | ----------- | ------- |
| Permissive: references average all copies, test-fold statistics, augmented probes | 94.9 | 12.7 |
| + z-score statistics from training subjects | 92.9 | 14.6 |
| + references from originals only (probe still included) | 87.1 | 22.7 |
| + held-out reference removed from training negatives | 93.7 | 14.9 |
| + unaugmented probes, all 13 claims | 99.3 | 3.7 |
| + probe removed from its own reference at test | 70.3 | 33.9 |
| + equal-size references | 67.9 | 36.8 |
| + probe's parent removed from training references | 83.8 | 24.6 |
| **+ view-balanced references (used for all results here)** | **79.1** | **28.9** |

### What carries the decision

| Verifier input or method | ROC-AUC (%) [95% CI] | EER (%) |
| ------------------------ | -------------------- | ------- |
| Full 78-D sequence | 79.1 [72, 85] | 28.9 |
| Same-view reference | 72.2 [63, 80] | 34.4 |
| Cross-view reference | 75.3 [68, 82] | 31.3 |
| Coordinates only | 80.0 [75, 85] | 28.6 |
| Joint angles only | 54.3 [48, 61] | 46.9 |
| Velocities only | 57.1 [52, 62] | 43.4 |
| Static (per-clip time mean) | 77.8 [71, 85] | 30.3 |
| Dynamic (clip mean removed) | 59.2 [54, 64] | 42.3 |
| Frame order shuffled | 81.2 [77, 85] | 26.9 |
| Torso-scaled coordinates | 77.7 [72, 83] | 28.2 |
| Pool-then-compare Siamese | 74.6 [65, 84] | 32.6 |
| Raw + BiLSTM | 76.6 [69, 84] | 29.5 |
| Raw + Transformer | 76.8 [72, 82] | 30.4 |
| Per-timestep Euclidean distance (no training) | 49.0 [45, 53] | 51.6 |
| DTW distance (no training) | 48.7 [43, 54] | 53.0 |
| GaitGraph with CASIA-B weights | 57.7 [52, 64] | 42.4 |

The separation comes mainly from **per-clip body configuration**, not walking dynamics. Architecture differences are small relative to the confidence intervals.

### CASIA-B

Public benchmark using the HRNet poses released by GaitGraph, restricted to the eight joints shared with COCO in 2-D (36-D). 50 unseen test subjects, ROC-AUC, same-view reference.

| Method | Normal | Bag | Clothing |
| ------ | ------ | --- | -------- |
| Temporal CNN, same-view training | 95.3 | 91.9 | 85.1 |
| Temporal CNN, mixed-view training | 97.5 | 93.3 | 80.9 |
| Static template (no training) | 91.6 | 86.8 | 76.1 |
| GaitGraph (pretrained) | 99.8 | 99.4 | 98.8 |

GaitGraph outperforms this verifier on every condition and is far more stable across views. With a 90° reference and other-view probes, mixed-view training reaches 83.9 / 80.4 / 68.0 against GaitGraph's 99.5 / 98.7 / 98.1.

### Face-swap clips

Three FaceFusion/InSwapper clips (face-only mask), each scored by models that exclude both its body and face subjects, over 3 seeds. The claimed (face) identity was rejected in **7 of 9** runs and the true body ranked first in **6 of 9**. Other enrolled identities were often accepted too, so a claim of one of those would pass. PCK@0.05 between source and swapped pose was 67–89%. Three clips from one generator are an existence check and yield no detection rate.

### Limitations

13 subjects give wide intervals. There is no labelled session, clothing or environment variation, and frame rate differs between subjects, so identity is partly confounded with capture device. The pose estimator sees the whole image, so dropping facial landmarks does not make it independent of the face.

### Reproducing these numbers

The scripts in this repository (`scripts/evaluation/`, `outputs/evaluation/`, `outputs/ablation/`, the figures and the enrolled signatures) implement the **earlier, permissive protocol**. Their output does not match the tables above, and code for the recording-disjoint protocol and the CASIA-B experiments is not included here.

## Architecture

The verification decision and the auxiliary embedding branch are two separate lanes that do not join — only the verification path produces the verdict.

```
                Video features V, claimed signature C
                       both: (batch, T=60, 78)
                              │
        ┌─────────────────────┴─────────────────────┐
        │                                             │
  VERIFICATION PATH (trained,                AUXILIARY BRANCH (not on the
  produces the AUTHENTIC/DEEPFAKE verdict)   decision path — enrolment/GradCAM only)
  ─────────────────────────────────          ──────────────────────────────────
  combined = [V-C ‖ |V-C| ‖ V⊙C]             GaitEncoder: 1D CNN + residual
    (batch, T, 234)                          blocks, 78 → 64 → 128, on V alone
        │                                             │
  Temporal CNN (k=7,5,3; 234→64→64→32)       DualPathTemporalModel:
        │                                     BiLSTM(h=64) ‖ Transformer(d=128,
  AdaptiveAvgPool1d → MLP(32→32→2)            h=4, L=2) → fused 128-dim embedding
        │                                             │
  softmax → P(AUTHENTIC)                     (IdentityVerifier + standalone
        │                                     classifier also live here)
  AUTHENTIC / DEEPFAKE
  ─────────────────────                       ──────────────────────────────
  133,058 params (15.7%)                       715,556 params (84.3%)
  on the decision path                         not on the decision path
```

- **Training**: PyTorch on CUDA (RTX 3050)
- **Feature extraction**: MediaPipe Pose Landmarker (CPU), `pose_landmarker_lite`. `utils/pose_extraction_gpu.py` (TensorFlow MoveNet) exists for reference only and is not used for any reported result.

## Project Structure

```
├── scripts/
│   ├── run_pipeline.py              # End-to-end pipeline orchestrator
│   ├── preprocessing/
│   │   ├── augment_videos.py        # 16x data augmentation
│   │   ├── preprocess_videos.py     # MediaPipe feature extraction
│   │   └── extract_faces.py         # Source-face extraction for FaceFusion
│   ├── training/
│   │   └── train.py                 # Model training with balanced sampling
│   ├── evaluation/
│   │   ├── evaluate.py              # Single-checkpoint + LOOCV evaluation
│   │   ├── ablation_loocv.py        # Definitive paired LOOCV ablation
│   │   ├── ablation_study.py        # Superseded ablation (kept for provenance)
│   │   ├── run_gradcam.py           # Explainability (gradient-times-input + Grad-CAM)
│   │   ├── visualize_keypoints.py   # Publication figure generation
│   │   └── verify_gait_preservation.py  # Gait-preservation check on face-swap clips
│   ├── generate_figures/            # Figures 5-11, generated from outputs/*.json
│   ├── inference/
│   │   └── inference.py             # Single video prediction
│   └── enrollment/
│       └── enroll_identities.py     # Build identity gait signatures
├── models/
│   ├── gait_encoder.py              # 1D CNN spatial encoder (auxiliary branch)
│   ├── temporal_model.py            # BiLSTM + Transformer dual path (auxiliary branch)
│   ├── identity_verifier.py         # Siamese comparator (auxiliary branch)
│   └── full_pipeline.py             # Model assembly; the trained verification head
├── utils/
│   ├── pose_extraction.py           # MediaPipe 78-dim feature extractor (used)
│   ├── pose_extraction_gpu.py       # MoveNet extractor (reference only, unused)
│   ├── data_loader.py               # Dataset with balanced pair sampling
│   ├── gradcam.py                   # Grad-CAM + gradient-times-input attribution
│   ├── visualization.py             # Plotting utilities
│   └── logger.py                    # Logging utility
├── figures/                         # Figures (1-4 conceptual, 5-11 generated from evaluation output)
├── tests/
│   └── smoke_test.py                # End-to-end pipeline smoke test (no data/GPU needed)
├── ieee_scripts/                    # Setup/verification scripts for the IEEE DataPort release
├── data/
│   ├── videos/                      # Original walking videos
│   ├── augmented_videos/            # Augmented training videos
│   └── gait_features/               # Extracted features (.pkl)
├── outputs/
│   ├── checkpoints/                 # Model checkpoints
│   ├── evaluation/                  # LOOCV results
│   ├── ablation/                    # Ablation study results
│   └── gradcam/                     # GradCAM / attribution visualizations
├── DOCUMENTATION/                   # Dataset abstract, technical overview
├── LICENSE
├── CONTRIBUTING.md
├── pyproject.toml                   # Package config (pip install -e .)
└── requirements.txt                 # Python dependencies
```

## Setup

### Requirements

- Python 3.9+
- NVIDIA GPU with CUDA (for training)
- ~6 GB GPU memory (RTX 3050 or equivalent)

### Installation

```bash
git clone https://github.com/Arhaan-P/DeepFake-Detection.git
cd DeepFake-Detection
pip install -e .
pip install -r requirements.txt
```

The editable install (`pip install -e .`) makes the `models` and `utils` packages importable from any script location. See `CONTRIBUTING.md` for the full development setup, including the smoke test and lint tooling.

### Data Preparation

1. Place walking videos in `data/videos/` named as `{Name}_{View}{Number}.mp4` (e.g., `SubjectA_F1.mp4`, `SubjectB_S2.mp4`)
2. Place deepfake videos in `data/deepfake/`

## Usage

### Full Pipeline

```bash
python scripts/run_pipeline.py --videos_dir data/videos --augmented_dir data/augmented_videos
```

### Step-by-Step

```bash
# 1. Augment videos (16x)
python scripts/preprocessing/augment_videos.py --input_dir data/videos --output_dir data/augmented_videos

# 2. Extract gait features (MediaPipe, 78-dim)
python scripts/preprocessing/preprocess_videos.py --videos_dir data/videos --augmented_dir data/augmented_videos --output data/gait_features/gait_features.pkl

# 3. Enroll identities (--from_features required, otherwise this defaults to re-processing raw videos)
python scripts/enrollment/enroll_identities.py --from_features --features_file data/gait_features/gait_features.pkl

# 4. Train model
python scripts/training/train.py --features_file data/gait_features/gait_features.pkl --epochs 50

# 5. Evaluate (single checkpoint)
python scripts/evaluation/evaluate.py --checkpoint outputs/checkpoints/checkpoint_epoch_best.pth --save_plots --save_results

# 6. Run LOOCV (13-fold cross-validation)
python scripts/evaluation/evaluate.py --loocv --loocv_epochs 30

# 7. Run the architecture ablation (earlier protocol)
python scripts/evaluation/ablation_loocv.py

# 8. Run explainability analysis
python scripts/evaluation/run_gradcam.py

# 9. Inference on a single video
python scripts/inference/inference.py --video path/to/video.mp4 --claimed_identity "PersonName"

# 10. Generate deepfakes using FaceFusion
# First, activate FaceFusion environment and run GUI (manual process)
cd ../facefusion
conda activate facefusion
python facefusion.py run --ui-layouts default
# Then configure: inswapper_128_fp16 model, strict memory, face-only mask
# Generate face-swaps: save as data/deepfake/{BodyPerson}_body_{FacePerson}_face.mp4

# 11. Verify gait preservation in face-swapped videos -- takes no arguments,
# auto-discovers all data/deepfake/*_body_*_face.mp4 pairs
python scripts/evaluation/verify_gait_preservation.py

# 12. Run inference on deepfake video to detect it
python scripts/inference/inference.py --video data/deepfake/{BodyPerson}_body_{FacePerson}_face.mp4 --claimed_identity "{FacePerson}"
```

### Inference Output

```
AUTHENTIC — Verified as SubjectA    (similarity: 0.87, confidence: 0.92)
DEEPFAKE OF SubjectA                (similarity: 0.23, confidence: 0.95)
```

## Evaluation Metrics

| Metric           | Description                           |
| ---------------- | -------------------------------------- |
| AUC-ROC          | Area under ROC curve                  |
| EER              | Equal Error Rate (FAR = FRR)          |
| F1 Score         | Harmonic mean of precision and recall |
| Precision        | True positives / predicted positives  |
| Recall           | True positives / actual positives     |
| Confusion Matrix | TP, FP, TN, FN breakdown              |

### Cross-Validation

13-fold leave-one-subject-out: every recording of the held-out subject (original and all augmentations) is withheld from training, and normalisation statistics are computed from the remaining 12 subjects. References must also exclude the probe and be view-balanced; see [Results](#results).

## Feature Extraction

MediaPipe Pose extracts 33 3D landmarks per frame; 12 gait-relevant landmarks are retained. The gait feature vector (78-dim) comprises:

| Component               | Dimensions | Description                              |
| ------------------------ | ---------- | ------------------------------------------ |
| Normalized coordinates   | 36 (12×3)  | Hip-centered x,y,z of 12 gait keypoints    |
| Joint angles             | 6          | Knee, hip, ankle flexion angles             |
| Velocities               | 36 (12×3)  | Frame-to-frame coordinate deltas            |

## Future Work (research roadmap)

The *Future Plan for Gait Analysis* roadmap is implemented around the frozen baseline model, apart from the depth-camera items. It adds pluggable pose estimators (MediaPipe variants, RTMPose, ViTPose, RTMW3D), gait-cycle and rhythm analysis, biomechanical feature families, alternative verifiers (BiLSTM, Transformer, ST-GCN, frequency branch, Siamese), robustness and cross-view protocols, forensic explanation reports, and a real-time multi-camera verifier. All 47 experiments run under one stricter subject-disjoint protocol, with 3 seeds and paired significance tests.

Under that protocol the baseline scores **85.2% ROC-AUC**. It excludes the probe from its reference but does not balance views, so it is not comparable with the 79.1% above. Headline findings: coordinates alone carry most of the identity signal; stronger pose estimators clean up the keypoints but give only small verification gains; rhythm features need longer clips than this corpus has; and larger verifiers do worse on 13 subjects.

- Result tables and figures: `outputs/future_work/report/`, `outputs/future_work/figures/`
- Recording protocol for new subjects: [`DOCUMENTATION/DATA_COLLECTION_PROTOCOL.md`](DOCUMENTATION/DATA_COLLECTION_PROTOCOL.md)
- Code: `scripts/future_work/`, `configs/future_work/`, and the future-work modules listed in `utils/__init__.py`

## Citation

If you use this work, please cite the paper and the dataset:

```bibtex
@misc{penwala2026gaitdeepfake,
  title  = {Detecting Face-Swap Deepfakes by Verifying Skeletal Gait Dynamics},
  author = {Penwala, Arhaan and Arun Raja K, Abhishek and Bharti, Aditya and Sharma, Vibhav and Johnson, Deepika Roselind},
  year   = {2026}
}

@misc{gaitdeepfake13,
  author    = {Penwala, Arhaan and Kodeeswaran, Abhishek Arun Raja and
               Bharti, Aditya and Johnson, Deepika Roselind},
  title     = {Deepfake Detection Using Gait Analysis ({GaitDeepfake-13})},
  year      = {2026},
  doi       = {10.21227/ngh5-b637},
  note      = {IEEE DataPort}
}
```

## License

MIT — see [LICENSE](LICENSE).
