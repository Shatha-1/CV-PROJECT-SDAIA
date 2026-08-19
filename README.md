# 🛟 Drowning Detection — Computer Vision Safety System

An end-to-end computer vision project built with **Ultralytics YOLOv8** for swimming-pool safety analysis.

The system fine-tunes a YOLO model to detect and classify swimmers as `drowning` or `swimming`, performs **pose estimation** as an additional computer-vision task, applies **object tracking** to real pool video using OpenCV, evaluates the trained model with real validation metrics, performs confidence and IoU threshold analysis, and exports the final model to **ONNX**.

> **Educational Prototype:** This project is not a certified life-safety system and should not replace trained lifeguards or approved pool-safety procedures.

---

## 👥 Team

* Shatha Hamad Bin Mana
* Nourah Bader Aldaham
* Norah Almuqbil
* Ghalia Ahmad Alabudi
* Fadwa Nasser Aldukhi
* Leen bader Alzmami

---

# 📌 Project Overview

Drowning can happen quickly and may not always involve obvious movement.

This project explores how computer vision can assist swimming-pool monitoring by combining:

* Custom YOLO object detection
* Swimming vs. drowning classification
* Pose estimation
* Object tracking
* Real-world video analytics
* Model validation
* False-positive and false-negative analysis
* Confidence and IoU threshold selection
* Custom model training
* ONNX model export

The project demonstrates a complete Ultralytics computer-vision workflow from **dataset preparation to deployment-oriented export**.

---

# 🎯 Problem Statement

Human lifeguards are essential for pool safety, but continuously monitoring every swimmer can be challenging.

This project investigates whether computer vision can provide an additional monitoring layer by:

1. Detecting swimmers.
2. Classifying their state as `swimming` or `drowning`.
3. Tracking detected swimmers across video frames.
4. Analyzing real swimming-pool footage.
5. Evaluating the model's strengths and failure cases.
6. Exporting the trained model for future deployment.

---

# 🧠 Computer Vision Tasks

| Task             | Model / API        | Purpose                                    |
| ---------------- | ------------------ | ------------------------------------------ |
| Object Detection | Fine-tuned YOLOv8n | Detect and classify swimmers               |
| Pose Estimation  | `yolov8n-pose.pt`  | Additional vision task beyond detection    |
| Object Tracking  | `model.track()`    | Track swimmers across video frames         |
| Video Analytics  | OpenCV             | Capture, process, annotate, and save video |
| Model Validation | `model.val()`      | Evaluate model performance                 |
| Custom Training  | `model.train()`    | Fine-tune YOLO on custom data              |
| Model Export     | `model.export()`   | Export the trained model to ONNX           |

---

# 🏗️ System Architecture

The system is divided into **five main stages**:

```text
                 ┌───────────────────────────────┐
                 │      Roboflow Dataset         │
                 │ drowning / swimming images    │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                 ┌───────────────────────────────┐
                 │     Dataset Preparation        │
                 │  Train / Validation / Test     │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                 ┌───────────────────────────────┐
                 │       Custom Training          │
                 │       YOLOv8n + model.train()  │
                 └───────────────┬───────────────┘
                                 │
                                 ▼
                           ┌───────────┐
                           │  best.pt  │
                           └─────┬─────┘
                                 │
          ┌──────────────────────┼───────────────────────┐
          │                      │                       │
          ▼                      ▼                       ▼
┌───────────────────┐   ┌────────────────────┐   ┌────────────────────┐
│ Detection          │   │ Model Evaluation   │   │ Video Analytics    │
│ model.predict()    │   │ model.val()        │   │ OpenCV             │
│                   │   │                    │   │ model.track()      │
└─────────┬─────────┘   │ Precision          │   └─────────┬──────────┘
          │             │ Recall             │             │
          │             │ mAP50              │             ▼
          │             │ mAP50-95           │   ┌────────────────────┐
          │             │ Threshold Analysis │   │ tracked_output.mp4 │
          │             └────────────────────┘   └────────────────────┘
          │
          ▼
┌───────────────────────┐
│ Pose Estimation       │
│ yolov8n-pose.pt       │
└───────────────────────┘

                                 │
                                 ▼
                        ┌──────────────────┐
                        │ Model Export     │
                        │ ONNX             │
                        │ best.onnx        │
                        └──────────────────┘
```

---

# 🔄 End-to-End Workflow

```text
Dataset
   ↓
Fine-Tune YOLOv8n
   ↓
best.pt
   ↓
┌───────────────────────────────────┐
│                                   │
├── Detection Inference             │
│   model.predict()                 │
│                                   │
├── Pose Estimation                 │
│   yolov8n-pose.pt                 │
│                                   │
├── Model Evaluation                │
│   model.val()                     │
│                                   │
├── Threshold Analysis              │
│   Confidence + IoU                │
│                                   │
├── Real Video Tracking             │
│   OpenCV + model.track()          │
│                                   │
└── ONNX Export                     │
    model.export()                  │
```

---

# 📊 Dataset

**Dataset:** Drowning Detection Dataset
**Source:** Roboflow Universe
**Creator:** liptwo
**License:** CC BY 4.0
**Size:** 496 images
**Classes:** 2

Classes:

* `drowning`
* `swimming`

Format:

* YOLOv8
* Images
* YOLO `.txt` labels
* `data.yaml`

Dataset source:

https://universe.roboflow.com/liptwo-z7hes/drowning-detection-qsuzf

The dataset itself is not stored inside this GitHub repository.

---

# 🏋️ Custom Model Training

The project fine-tunes a pretrained **YOLOv8n** model using the Roboflow drowning dataset.

The project does **not** use the `coco8` demonstration dataset as the final custom-training dataset.

Training was executed using:

```python
model.train(
    data=data_yaml,
    epochs=30,
    imgsz=640,
    batch=16,
    patience=8,
    name="drowning_detection"
)
```

## Training Configuration

| Parameter  |   Value |
| ---------- | ------: |
| Base Model | YOLOv8n |
| Epochs     |      30 |
| Image Size |     640 |
| Batch Size |      16 |
| Patience   |       8 |

---

## Training Interpretation

During the executed training run:

* localization loss decreased,
* classification loss decreased,
* validation performance improved,
* and the model achieved strong mAP50 performance.

The dataset remains relatively small, which may limit model generalization.

Possible improvements include:

* balancing both classes,
* increasing normal-swimming examples,
* adding more drowning/distress examples,
* increasing camera-angle diversity,
* improving lighting diversity,
* and using stronger augmentation.

---

# 🔍 Core Vision Inference

After training, the best model weights were loaded and real inference was performed using:

```python
model.predict(...)
```

Predictions were executed on real test images.

Annotated prediction outputs were saved as execution evidence.

---

# 🦴 Additional Vision Task — Pose Estimation

The project includes a task beyond plain object detection using:

```text
yolov8n-pose.pt
```

The pose model detects human body keypoints.

Pose estimation was executed on real test images and provides additional information about swimmer posture.

The pose model uses official pretrained Ultralytics weights and was not custom-trained on the drowning dataset.

---

# 🎥 Real-World Video Analytics

The model was applied to real swimming-pool video using OpenCV.

One of the videos used shows a **man swimming in a pool**.

The video pipeline is:

```text
Swimming Video
      ↓
cv2.VideoCapture
      ↓
Read Frame
      ↓
YOLO model.track()
      ↓
Persistent Tracking
      ↓
Draw Predictions
      ↓
cv2.VideoWriter
      ↓
tracked_output.mp4
```

Tracking was implemented using:

```python
best_model.track(
    frame,
    persist=True,
    conf=0.4,
    verbose=False
)
```

`persist=True` allows tracking information to continue across consecutive frames.

During development, different swimming-pool videos were tested. Therefore, frame counts and tracking results can differ between individual runs.

The executed notebook remains the evidence for its own captured outputs.

---

# 📈 Results From an Executed Run

| Metric                    |     Value |
| ------------------------- | --------: |
| mAP50                     | **0.870** |
| mAP50-95                  | **0.531** |
| Precision                 | **0.858** |
| Recall                    | **0.791** |
| Video Frames Processed    |   **526** |
| Tracked Detections Logged |    **91** |

These values are preserved from the recorded project run and are not intended to overwrite any previously captured notebook output.

---

# 📊 Model Evaluation

The trained model was evaluated using:

```python
model.val(...)
```

The validation run produced:

* **Precision:** 0.858
* **Recall:** 0.791
* **mAP50:** 0.870
* **mAP50-95:** 0.531

---

## Precision

Precision measures how often positive predictions made by the model are correct.

A higher precision helps reduce unnecessary false alarms.

---

## Recall

Recall measures how many actual target instances the model successfully detects.

For a swimming-pool safety application, Recall is especially important because missing a dangerous event is a **false negative**.

---

## mAP50

The model achieved:

**mAP50 = 0.870**

This measures object-detection performance at an IoU threshold of 0.50.

---

## mAP50-95

The model achieved:

**mAP50-95 = 0.531**

This evaluates performance across IoU thresholds from 0.50 to 0.95.

The lower result compared with mAP50 shows that precise bounding-box localization becomes more difficult under stricter overlap requirements.

---

# ⚠️ Failure Analysis

## False Positive

Example:

```text
Actual:
Swimming

Prediction:
Drowning
```

Possible consequences:

* unnecessary alarm,
* lifeguard distraction,
* alarm fatigue.

---

## False Negative

Example:

```text
Actual:
Drowning

Prediction:
Swimming or no detection
```

Possible consequence:

A real dangerous event may not be detected.

For this project, false negatives are considered especially important.

---

# ⚠️ Observed Model Limitation

The executed validation results showed a noticeable model bias toward the:

```text
drowning
```

class.

The `swimming` class was not adequately demonstrated in the recorded validation results.

Therefore, the reported metrics should **not** be interpreted as proof that the current model reliably distinguishes drowning from normal swimming in real deployment.

Potential reasons include:

* small dataset,
* class imbalance,
* limited normal-swimming examples,
* different camera angles,
* water reflections,
* and lighting differences.

---

# 🎚️ Confidence & IoU Threshold Selection

A dedicated threshold experiment was executed to evaluate different combinations of:

### Confidence Threshold

* 0.25
* 0.40
* 0.50

### NMS IoU Threshold

* 0.50
* 0.60
* 0.70

---

## Threshold Experiment Results

| Confidence |  IoU |  Precision |     Recall |      mAP50 |   mAP50-95 |
| ---------: | ---: | ---------: | ---------: | ---------: | ---------: |
|       0.25 | 0.50 | **0.8391** | **0.8690** | **0.8238** | **0.4951** |
|       0.25 | 0.60 |     0.8202 |     0.8690 |     0.8192 |     0.4946 |
|       0.25 | 0.70 |     0.8580 |     0.7914 |     0.8133 |     0.4956 |
|       0.40 | 0.50 |     0.8931 |     0.7955 |     0.7640 |     0.4558 |
|       0.40 | 0.60 |     0.8689 |     0.7894 |     0.7612 |     0.4601 |
|       0.40 | 0.70 |     0.8580 |     0.7914 |     0.7582 |     0.4619 |
|       0.50 | 0.50 |     0.8919 |     0.7857 |     0.7551 |     0.4499 |
|       0.50 | 0.60 |     0.8684 |     0.7857 |     0.7525 |     0.4544 |
|       0.50 | 0.70 |     0.8571 |     0.7857 |     0.7496 |     0.4541 |

---

## Selected Configuration

The selected safety-oriented configuration is:

```text
Confidence = 0.25
NMS IoU    = 0.50
```

Results:

* **Precision:** 0.8391
* **Recall:** 0.8690
* **mAP50:** 0.8238
* **mAP50-95:** 0.4951

---

## Why These Thresholds Were Selected

For a pool-safety prototype, **Recall was prioritized**.

The combination:

```text
Confidence = 0.25
IoU = 0.50
```

produced the highest Recall:

```text
Recall = 0.8690
```

among the tested configurations.

A lower confidence threshold may increase false-positive alerts, but it can reduce the probability of filtering out potentially important detections.

For this safety-oriented use case, missing a possible distress event is considered more critical than generating an additional false alarm.

> The NMS `iou=` value is different from the IoU thresholds used to calculate `mAP50` and `mAP50-95`.

---

# 🚨 Alert Logic

Object tracking creates a foundation for future temporal alert logic.

A drowning-risk alert should not rely on a single video frame because one classification may be incorrect.

A future system could use:

```text
Track ID
   ↓
Repeated drowning predictions
   ↓
Temporal confirmation
   ↓
Possible distress alert
```

The temporal alert mechanism is documented as **future work** and is not claimed as an already implemented safety feature.

---

# 🚀 Deployment & Export

The trained YOLO model was exported using:

```python
model.export(format="onnx")
```

The resulting model:

```text
best.onnx
```

provides a portable deployment-oriented representation.

---

## Why ONNX?

ONNX was selected because it:

* reduces dependence on the training environment,
* supports ONNX Runtime,
* allows integration with lightweight applications,
* and provides a path toward edge or local inference.

Possible future deployment targets include:

* Streamlit
* FastAPI
* ONNX Runtime
* Edge devices

---

# 📂 Repository Structure

```text
Drowning-Detection/
│
├── Drowning_Detection_Capstone.ipynb
│
├── README.md
│
├── requirements.txt
│
└── .gitignore
```

---

# ⚙️ Prerequisites

Recommended environment:

* Python 3.10+
* Google Colab
* NVIDIA T4 GPU or similar
* Ultralytics
* OpenCV
* Roboflow
* ONNX

A Roboflow account and API key are required for automatic dataset downloading.

---

# ▶️ How to Run

1. Clone or download the repository.

2. Open:

```text
Drowning_Detection_Capstone.ipynb
```

in Google Colab.

3. Select:

```text
Runtime
→ Change runtime type
→ T4 GPU
```

4. Add the Roboflow API key to Colab Secrets using:

```text
ROBOFLOW_API_KEY
```

5. Run the notebook cells from top to bottom.

6. Upload the requested swimming-pool video when prompted.

---

# 📦 Expected Outputs

The project produces:

## Training

* Training logs
* Loss curves
* Trained YOLO weights

## Evaluation

* Precision
* Recall
* mAP50
* mAP50-95
* Threshold comparison results

## Detection

* Annotated prediction images

## Pose Estimation

* Body-keypoint images

## Video Analytics

```text
tracked_output.mp4
```

## Deployment

```text
best.onnx
```

---

# ✅ Evidence of Execution

The submitted notebook contains executed cells and captured outputs.

The project includes real calls to:

```text
model.train()
model.val()
model.predict()
model.track()
model.export()
```

and also performs pose estimation using task-specific Ultralytics weights.

The notebook therefore demonstrates real execution rather than only theoretical code.

---

# 📝 Git & Version Control

The repository is maintained incrementally using meaningful commit messages.

Example commits:

```text
Initial project structure
Add Roboflow dataset setup
Add custom YOLO training
Add validation and evaluation
Add detection and pose inference
Add OpenCV swimmer tracking
Add threshold selection experiment
Add ONNX export
Update project documentation
```

---

# 🔐 `.gitignore`

Sensitive and generated files should not be committed.

Recommended exclusions include:

```gitignore
.env
*.key

datasets/
runs/

*.pt
*.onnx

__pycache__/
*.pyc

.ipynb_checkpoints/
```

API keys must never be uploaded to GitHub.

---

# ⚠️ Limitations

The current project has several limitations:

1. Dataset size is relatively small.
2. Classes may not be adequately balanced.
3. The model tends to over-predict `drowning`.
4. Validation does not prove reliable two-class generalization.
5. Performance depends on lighting and camera angle.
6. Water reflections may affect detections.
7. Swimmer scale and movement affect performance.
8. Tracking results can vary between input videos.
9. Temporal drowning confirmation is not yet implemented.
10. The project is not a certified safety system.

---

# 🔮 Future Work

Future improvements include:

* increasing dataset size,
* balancing `swimming` and `drowning`,
* collecting more normal-swimming examples,
* adding simulated distress examples,
* testing more pool-camera angles,
* improving augmentation,
* improving real-world tracking,
* implementing temporal smoothing,
* adding persistent drowning-risk alerts,
* comparing additional YOLO models,
* deploying with Streamlit or FastAPI,
* testing ONNX inference,
* and evaluating multiple independent pool videos.

---

# 🎓 Training Program Attribution

This project was completed under the:

**Computer Vision for Developers with Ultralytics**

training program.

Delivered by:

**SDAIA Academy via Learning Space**

Program duration:

**16 August 2026 – 20 August 2026**

Format:

**5-day on-site program — 30 training hours**

SDAIA Academy GitHub:

https://github.com/SDAIAAcademy

---

# 📌 Conclusion

This capstone demonstrates an end-to-end Ultralytics computer-vision workflow:

```text
Dataset
  ↓
Custom Training
  ↓
Model Validation
  ↓
Detection
  ↓
Pose Estimation
  ↓
Real-World Video Tracking
  ↓
Confidence & IoU Analysis
  ↓
ONNX Export
```

The project demonstrates both the capabilities and limitations of applying computer vision to swimming-pool safety monitoring.

The current system is intended for **educational and experimental purposes only**.
