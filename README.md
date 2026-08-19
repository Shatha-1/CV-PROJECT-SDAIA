# Drowning Detection — Computer Vision Safety System

A real-time pool safety system built with **Ultralytics YOLOv8** that detects swimmers in
distress (drowning vs. normal swimming) from camera footage, tracks each person across video
frames, and can trigger alerts for lifeguards or automated monitoring systems.

## Team

- Shatha Hamad Bin Mana
- Nourah Bader Aldaham
- Norah Almuqbil
- Ghalia Ahmad Alabudi
- Fadwa Nasser Aldukhi

## Problem it solves

Drowning can happen silently and quickly, and human lifeguards cannot watch every part of a
pool at all times. This project prototypes a computer-vision assistant that continuously
analyzes pool camera footage, classifies each swimmer's state (`swimming` vs. `drowning`), and
tracks individuals over time so that a sustained "drowning" classification can be flagged
automatically.

## Tasks & models used

| Task | Model | Purpose |
|---|---|---|
| Object Detection | YOLOv8n fine-tuned on custom dataset | Detect & classify swimmers as `drowning` / `swimming` |
| Pose Estimation | YOLOv8n-pose (pretrained) | Extract swimmer body keypoints as an additional visual cue |
| Object Tracking | `model.track()` (ByteTrack, built into Ultralytics) | Maintain a persistent ID per swimmer across video frames |

## Dataset

- **Source:** [Drowning Detection Dataset](https://universe.roboflow.com/liptwo-z7hes/drowning-detection-qsuzf) by liptwo, via Roboflow Universe
- **License:** CC BY 4.0
- **Size:** 496 images, 2 classes (`drowning`, `swimming`)
- **Format:** YOLOv8 (images + `.txt` labels + `data.yaml`)

The dataset is **not** included in this repository (see `.gitignore`) — download it yourself
using the steps below.

## Project structure

```
.
├── Drowning_Detection_Capstone.ipynb   # main notebook: training, evaluation, tracking, export
├── README.md
├── .gitignore
└── requirements.txt
```

## Prerequisites

- Python 3.10+ (or Google Colab, recommended — free GPU)
- A free [Roboflow](https://roboflow.com) account and API key
- A short pool/swimming video clip for the video-analytics step (free stock footage works —
  e.g. [Pixabay](https://pixabay.com/videos/search/swimming%20pool/) or
  [Pexels](https://www.pexels.com/search/videos/pool/), no attribution required)

## How to run

1. Open `Drowning_Detection_Capstone.ipynb` in Google Colab.
2. `Runtime → Change runtime type → T4 GPU`.
3. Add your Roboflow API key as a Colab secret named `ROBOFLOW_API_KEY`
   (key icon 🔑 in the left sidebar).
4. Run all cells top to bottom (`Runtime → Run all`).
   - Cells will download the dataset, fine-tune YOLOv8n, evaluate it, run detection and pose
     inference on test images, run tracking on your uploaded video, and export the trained
     model to ONNX.
5. When prompted, upload a short pool video for the tracking step.

## Results (from an executed run)

| Metric | Value |
|---|---|
| mAP50 | 0.870 |
| mAP50-95 | 0.531 |
| Precision | 0.858 |
| Recall | 0.791 |
| Video frames processed (tracking) | 526 |
| Tracked detections logged | 91 |

**Key finding from evaluation:** the fine-tuned model shows a strong bias toward predicting the
`drowning` class — the `swimming` class barely appears in validation/test predictions. This is
analyzed in detail in the notebook's Interpretation section: it's most likely caused by class
imbalance in the small (496-image) dataset, and it means the current model would produce
frequent false-positive drowning alerts on normal swimmers. See the notebook for the full
discussion and next steps (rebalancing the dataset, more diverse `swimming` examples, temporal
smoothing of alerts using tracked IDs).

## Expected output when you run it yourself

- Training curves and metrics logged under `runs/detect/drowning_detection/`
- Validation metrics printed: mAP50, mAP50-95, precision, recall
- Annotated detection & pose images saved by Ultralytics under `runs/`
- `tracked_output.mp4` — the input video annotated with tracked bounding boxes and IDs
- `best.onnx` — the exported, deployment-ready model

## Deployment target

Exported to **ONNX** — a portable format that decouples inference from the full
PyTorch/Ultralytics stack, suitable for serving through a lightweight app (Streamlit/FastAPI)
on hardware near the pool camera without needing a full training environment installed.

## Training program attribution

This project was completed as the capstone for **Computer Vision for Developers with
Ultralytics**, delivered by **SDAIA Academy** via Learning Space (5-day on-site capstone, 30
training hours).

**Cohort/Session dates:** August 16–20, 2026

SDAIA Academy on GitHub: https://github.com/SDAIAAcademy

## Notes & limitations

- The custom dataset trains detection/classification only (`drowning` vs `swimming`); pose
  estimation uses Ultralytics' official pretrained weights, not further fine-tuned on this data.
- Model performance depends heavily on camera angle/lighting; see the evaluation section in the
  notebook for a discussion of failure modes (false positives vs. false negatives) and why
  recall is prioritized over precision for a safety-critical use case.
- **Known limitation:** the current model over-predicts the `drowning` class (see Results
  above). It is not yet reliable enough for real deployment without further data collection and
  the temporal-smoothing alert logic discussed in the notebook.
