🛟 Drowning Detection — Computer Vision Safety System

An end-to-end computer vision project built with Ultralytics YOLOv8 for swimming-pool safety analysis. The system fine-tunes a YOLO model to detect and classify swimmers as drowning or swimming, performs pose estimation as an additional vision task, applies object tracking to real pool video through an OpenCV pipeline, evaluates the trained model with real validation metrics, and exports the final model to ONNX.

Educational prototype: This project is not a certified life-safety system and must not replace trained lifeguards or approved pool-safety procedures.

📌 Project Description

Drowning can happen quickly and may be difficult to identify from a single visual cue. This project explores how computer vision can assist pool monitoring by combining:

custom YOLO object detection,

swimmer-state classification through detection classes,

pose estimation,

persistent object tracking,

real-world video analytics,

model validation and failure analysis,

confidence and IoU threshold selection,

custom fine-tuning,

and ONNX export.

The capstone demonstrates a complete Ultralytics workflow from dataset preparation and training to evaluation, inference, real video processing, and deployment-oriented export.

🎯 Computer Vision Tasks & Models

Task

Model / API

Purpose

Object Detection

Fine-tuned YOLOv8n

Detect and classify swimmers as drowning or swimming

Pose Estimation

yolov8n-pose.pt

Additional computer-vision task beyond plain detection

Object Tracking

model.track()

Track detected swimmers across consecutive video frames

Video Analytics

OpenCV

Capture, process, annotate, and write real video

Model Validation

model.val()

Evaluate the trained model using real metrics

Custom Training

model.train()

Fine-tune YOLOv8n on a real external dataset

Model Export

model.export(format="onnx")

Export the trained model to ONNX

🔄 End-to-End Pipeline

Roboflow Dataset
      ↓
Train / Validation / Test
      ↓
Pretrained YOLOv8n
      ↓
Custom Fine-Tuning
model.train()
      ↓
    best.pt
      │
      ├── model.predict()
      │      ↓
      │   Detection Inference
      │
      ├── yolov8n-pose.pt
      │      ↓
      │   Pose Estimation
      │
      ├── model.val()
      │      ↓
      │   Precision / Recall
      │   mAP50 / mAP50-95
      │   Threshold Analysis
      │
      ├── OpenCV VideoCapture
      │      ↓
      │   model.track()
      │      ↓
      │   Annotated Frames
      │      ↓
      │   OpenCV VideoWriter
      │      ↓
      │   tracked_output.mp4
      │
      └── model.export(format="onnx")
             ↓
          best.onnx

📊 Dataset

Dataset: Drowning Detection Dataset
Source: Roboflow Universe
Creator: liptwo
License: CC BY 4.0
Size: 496 images
Classes: drowning, swimming
Format: YOLOv8

Dataset source:

https://universe.roboflow.com/liptwo-z7hes/drowning-detection-qsuzf

The dataset itself is not committed to this repository.

🏋️ Custom Training

The project fine-tunes a pretrained YOLOv8n model on the real Roboflow drowning dataset rather than re-running the coco8 demonstration dataset.

The executed training configuration includes:

Epochs: 30

Image size: 640

Batch size: 16

Patience: 8

Example training call:

model.train(
    data=data_yaml,
    epochs=30,
    imgsz=640,
    batch=16,
    patience=8,
    name="drowning_detection"
)

Training Interpretation

During training:

localization loss decreased,

classification loss decreased,

validation performance improved,

and the model achieved strong mAP50 performance on the available validation data.

The dataset is relatively small, so generalization remains an important limitation. Future training improvements should focus on:

balancing the two classes,

adding more normal-swimming examples,

increasing camera-angle diversity,

increasing lighting and water-reflection diversity,

and testing stronger augmentation.

🔍 Core Vision Inference

After training, the best model weights were loaded and real inference was executed on test images using the Ultralytics Python API:

model.predict(...)

Annotated outputs were captured and saved, providing execution evidence for the inference stage.

🦴 Additional Vision Task — Pose Estimation

To satisfy the requirement for a task beyond plain object detection, the project uses:

yolov8n-pose.pt

for pose estimation.

Pose inference was executed on real test images, producing body keypoints as an additional visual cue.

The pose model uses Ultralytics pretrained pose weights and was not fine-tuned on the drowning dataset.

🎥 Real-World Video Analytics

The trained model was applied to real swimming-pool video through an OpenCV pipeline:

Input Video
    ↓
cv2.VideoCapture
    ↓
Read Frame
    ↓
model.track(..., persist=True)
    ↓
Draw Predictions / Track Information
    ↓
cv2.VideoWriter
    ↓
tracked_output.mp4

A video containing a man swimming in a pool was used as one of the real-world test scenarios.

The project used more than one swimming-pool video during development. Therefore, frame counts and tracked detections can differ between video runs. The already-executed notebook remains the evidence for its own captured output, while the README preserves the separately recorded run results shown below.

📈 Results From an Executed Run

Metric

Value

mAP50

0.870

mAP50-95

0.531

Precision

0.858

Recall

0.791

Video frames processed (tracking)

526

Tracked detections logged

91

These values are preserved from the original recorded run and are not used to overwrite or alter any captured notebook output.

📊 Model Evaluation

A real validation run was executed using:

model.val(...)

Validation Metrics

Precision = 0.858

Recall = 0.791

mAP50 = 0.870

mAP50-95 = 0.531

Interpretation

Precision measures how often positive predictions are correct. Higher precision helps reduce unnecessary false alarms.

Recall measures how many true target instances are successfully detected. Recall is especially important in a pool-safety use case because a false negative could mean missing a potentially dangerous event.

mAP50 measures detection performance at IoU = 0.50.

mAP50-95 evaluates performance across stricter IoU thresholds from 0.50 to 0.95. The lower mAP50-95 score indicates that precise localization becomes more difficult under stricter overlap requirements.

⚠️ Failure Analysis

False Positive

Example:

Actual: swimming
Prediction: drowning

Possible impact:

unnecessary alerts,

lifeguard distraction,

reduced trust in the system.

False Negative

Example:

Actual: drowning
Prediction: swimming or no detection

Possible impact:

A real dangerous event may be missed.

Because this is a safety-oriented prototype, false negatives are particularly important.

Observed Limitation

The executed validation output showed a strong tendency toward the drowning class, while the swimming class was not adequately demonstrated in the reported validation output.

Therefore, the current validation metrics must not be interpreted as proof that the model reliably distinguishes normal swimming from drowning in real deployment.

🎚️ Confidence & IoU Threshold Selection

To explicitly document threshold selection, multiple combinations of confidence and NMS IoU were evaluated on the validation set.

Tested Values

Confidence:

0.25

0.40

0.50

NMS IoU:

0.50

0.60

0.70

Threshold Experiment Results

Confidence

IoU

Precision

Recall

mAP50

mAP50-95

0.25

0.50

0.8391

0.8690

0.8238

0.4951

0.25

0.60

0.8202

0.8690

0.8192

0.4946

0.25

0.70

0.8580

0.7914

0.8133

0.4956

0.40

0.50

0.8931

0.7955

0.7640

0.4558

0.40

0.60

0.8689

0.7894

0.7612

0.4601

0.40

0.70

0.8580

0.7914

0.7582

0.4619

0.50

0.50

0.8919

0.7857

0.7551

0.4499

0.50

0.60

0.8684

0.7857

0.7525

0.4544

0.50

0.70

0.8571

0.7857

0.7496

0.4541

Selected Threshold

The selected safety-oriented configuration is:

Confidence threshold = 0.25

NMS IoU threshold = 0.50

Precision = 0.8391

Recall = 0.8690

mAP50 = 0.8238

mAP50-95 = 0.4951

Why This Configuration Was Selected

For this safety-oriented prototype, Recall was prioritized because missing a possible drowning/distress event is considered more critical than generating an additional false-positive alert.

The confidence = 0.25 and IoU = 0.50 combination achieved the highest Recall (0.8690) among the tested configurations while maintaining reasonable precision.

This creates a deliberate trade-off:

lower confidence can increase false positives,

but it reduces the chance of filtering out potentially important detections.

The iou= value used for NMS/post-processing is different from the IoU thresholds used to compute mAP50 and mAP50-95.

🚨 Alert Logic

Persistent tracking provides a foundation for future temporal alert logic.

A real drowning-risk alert should not be triggered from only one frame because an isolated prediction may be incorrect.

A future extension could analyze repeated drowning predictions for the same tracked swimmer across a time window before generating an alert.

This temporal alert logic is documented as future work and is not claimed as an already implemented feature.

🚀 Deployment & Export

The trained model was successfully exported to ONNX using:

model.export(format="onnx")

The exported model:

best.onnx

provides a portable deployment-oriented representation.

Why ONNX?

ONNX was selected because it:

reduces dependency on the original training environment,

supports ONNX Runtime,

can be integrated with lightweight applications,

and provides a practical path toward future edge/local inference.

Possible future deployment options include Streamlit, FastAPI, and ONNX Runtime.

📂 Repository Structure

.
├── Drowning_Detection_Capstone.ipynb
├── README.md
├── requirements.txt
└── .gitignore

Drowning_Detection_Capstone.ipynb

Contains executed evidence for:

dataset preparation,

custom training,

validation,

detection inference,

pose estimation,

video tracking,

threshold analysis,

and ONNX export.

requirements.txt

Contains the Python dependencies required to execute the project.

.gitignore

Prevents secrets, datasets, generated runs, weights, and other unnecessary generated files from being committed.

⚙️ Prerequisites

Recommended environment:

Python 3.10+

Google Colab

GPU runtime such as NVIDIA T4

Ultralytics

OpenCV

Roboflow

ONNX

A Roboflow account and API key are required to download the dataset through the notebook.

▶️ How to Run

Clone or download this repository.

Open Drowning_Detection_Capstone.ipynb in Google Colab.

Select a GPU runtime such as T4 GPU.

Add the Roboflow API key to Colab Secrets using the name:

ROBOFLOW_API_KEY

Run the notebook cells from top to bottom.

When prompted, upload a short pool/swimming video.

Keep the executed outputs in the notebook as evidence of execution.

The complete workflow is:

Dataset Download
      ↓
Custom Training
      ↓
Validation
      ↓
Detection Inference
      ↓
Pose Estimation
      ↓
Real Video Tracking
      ↓
Threshold Evaluation
      ↓
ONNX Export

📦 Expected Outputs

A complete executed run produces:

Training

YOLO training logs

loss curves

trained weights

Evaluation

Precision

Recall

mAP50

mAP50-95

threshold-comparison output

Detection

annotated test images

Pose Estimation

annotated images containing body keypoints

Video Analytics

tracked_output.mp4

Deployment

best.onnx

✅ Evidence of Execution

The notebook contains executed cells and captured outputs.

The project includes real calls to:

model.train()
model.val()
model.predict()
model.track()
model.export()

and also executes pose estimation using task-specific YOLO pose weights.

This repository therefore provides evidence of actual execution rather than code that could theoretically run.

📝 Git & Version-Control Practices

The repository should be maintained using meaningful incremental commits rather than one final bulk upload.

Examples:

Initial project structure
Add Roboflow dataset integration
Add custom YOLO training
Add validation and metric interpretation
Add detection and pose inference
Add OpenCV video tracking
Add threshold selection experiment
Add ONNX export
Improve README documentation

The .gitignore should exclude:

.env
*.key
datasets/
runs/
*.pt
*.onnx
__pycache__/
.ipynb_checkpoints/

API keys and secrets must never be committed.

⚠️ Limitations

Current limitations include:

The dataset contains only 496 images.

The two classes may not be adequately balanced.

The model shows a tendency to over-predict drowning.

Validation does not adequately demonstrate reliable two-class generalization.

Performance depends on camera angle, lighting, water reflections, swimmer scale, and movement.

Tracking performance can vary between different input videos.

Temporal drowning-alert confirmation is not yet implemented.

The model has not been validated as a certified pool-safety product.

🔮 Future Work

Future improvements include:

increasing dataset size,

rebalancing drowning and swimming,

adding more normal-swimming examples,

adding more simulated distress examples,

testing additional pool-camera angles,

improving augmentation,

implementing temporal smoothing with persistent track IDs,

implementing a confirmed drowning-risk alert,

testing the exported ONNX model,

deploying through Streamlit or FastAPI,

and evaluating the model on multiple independent pool videos.

🎓 Training Program Attribution

This project was completed as the capstone for:

Computer Vision for Developers with Ultralytics

Delivered by:

SDAIA Academy via Learning Space

Program format:

5-day on-site capstone — 30 training hours

Cohort / Session Dates: 16 August 2026 – 20 August 2026

SDAIA Academy on GitHub:

https://github.com/SDAIAAcademy

📌 Final Note

This project demonstrates an end-to-end Ultralytics computer-vision workflow covering:

custom training → validation → detection inference → pose estimation → real-world video tracking → threshold selection → model export

while documenting both model performance and current limitations.
