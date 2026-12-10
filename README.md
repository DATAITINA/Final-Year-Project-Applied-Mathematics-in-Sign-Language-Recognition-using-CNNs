# Sign Language Recognition with CNNs

**Final Year Project — Applied Mathematics in Sign Language Recognition using Convolutional Neural Networks**

Real-time sign language gesture classification system developed as part of a B.Sc. Industrial Mathematics degree. The project applies deep learning and computer vision to classify hand gestures and produce speech output, with the goal of improving accessibility.

---

### Problem & Why It Matters

Communication barriers between deaf/hard-of-hearing individuals and the hearing population remain significant. Automated, real-time sign language recognition can reduce friction in everyday interactions. This project explores a practical CNN-based pipeline constrained by real-time performance and limited gesture classes.

---

### Architecture / Pipeline

```text
Webcam Feed
     │
     ▼
┌────────────────────┐
│ MediaPipe          │  ← hand tracking & landmarks
│ Hand Detection     │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Image Preprocessing│
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ CNN Classifier     │  ← ResNet50 (transfer learning)
│ (7 phrase classes) │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Speech Output      │  ← gTTS
└────────────────────┘
```

---

### Key Components

- CNN-based image classification
- ResNet50 pretrained on ImageNet, fine-tuned with transfer learning (TensorFlow/Keras)
- MediaPipe hand tracking
- Real-time webcam pipeline (OpenCV)
- Speech synthesis (gTTS)
- 7 everyday phrase classes, trained on a custom 3,500-image dataset

---

### Model

| Item | Detail |
|---|---|
| Backbone | ResNet50 (ImageNet weights), used as a feature extractor |
| Input | 224 × 224 RGB images |
| Head | GlobalAveragePooling2D → Dropout(0.5) → Dense(256, ReLU) → Dropout(0.3) → Dense(7, softmax) |
| Training | Adam optimizer, sparse categorical cross-entropy, accuracy metric; best checkpoint saved |
| Framework | TensorFlow / Keras |

### Dataset

A custom dataset of **3,500 images: 500 per class** across 7 everyday phrases:
*Good morning, How are you, I'm sorry, Take care, Thank you, What's up, You're welcome.*

---

### Tech Stack

| Area              | Technologies                          |
|-------------------|---------------------------------------|
| Deep Learning     | TensorFlow / Keras, CNNs, ResNet50 (transfer learning) |
| Computer Vision   | OpenCV, MediaPipe                     |
| Output            | gTTS                                  |
| Math Foundation   | Applied mathematics coursework        |

---

### Implementation Location

Core experimental notebooks and related work are maintained in the main journey repository:

→ **[Sign_Lang_using_gTTS.ipynb](https://github.com/DATAITINA/my-ai-journey/blob/main/Sign_Lang_using_gTTS.ipynb)**  
→ **[my-ai-journey](https://github.com/DATAITINA/my-ai-journey)**

This repository serves as the academic project record and entry point.

---

### Evaluation & Design Notes

- Focus on real-time feasibility rather than large-scale open-vocabulary recognition.
- ResNet50 transfer learning chosen to get strong features from a small dataset; dropout in the head limits overfitting.
- Limited to 7 phrase classes for controlled evaluation.
- Human-in-the-loop and confidence-aware extensions are natural next steps (see also Dokusure’s confidence pattern).

---

### Limitations & Future Work

- Small number of classes (7)
- Custom dataset of 3,500 images, limited in signer and background diversity
- No production API or deployment packaging in this repo
- Quantitative metrics (accuracy, latency, confusion matrix) should be documented more formally

**Future directions:** expand gesture vocabulary, add confidence thresholds, package as a FastAPI service, and collect more diverse training data.

---

### Status

Academic / research project. Primary implementation artifacts live in `my-ai-journey`.

**Author:** David Itina  
**Background:** B.Sc. Industrial Mathematics, Covenant University
