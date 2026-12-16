# ASLive: Real-Time American Sign Language Translation

**A Spatio-Temporal 1D-CNN approach to on-device, word-level sign language recognition.**

ASLive recognizes a vocabulary of **100 American Sign Language (ASL) words** from short video clips. It uses a compact, quantization-friendly 1D convolutional network trained on MediaPipe Holistic landmarks, and is designed to run offline on low-end Android smartphones.

![PyTorch](https://img.shields.io/badge/PyTorch-model-EE4C2C?logo=pytorch&logoColor=white)
![TensorFlow Lite](https://img.shields.io/badge/TensorFlow%20Lite-int8-FF6F00?logo=tensorflow&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Holistic-0097A7)
![Flutter](https://img.shields.io/badge/Flutter-app-02569B?logo=flutter&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-backend-000000?logo=flask&logoColor=white)

> Developed at the Department of Computer Science and Engineering, Kathmandu University, Dhulikhel, Nepal.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Model Conversion & Quantization](#model-conversion--quantization)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Known Limitations](#known-limitations)
- [Future Work](#future-work)
- [Authors](#authors)
- [Acknowledgments](#acknowledgments)
- [References](#references)

---

## Overview

Sign language is the primary mode of communication for the deaf and hard-of-hearing community, yet a shortage of interpreters and limited translation tools still create barriers in healthcare, education, and employment. Most existing recognition systems depend on server-side compute.

ASLive investigates whether a **compact deep learning model** can accurately recognize 100 sign-language words while staying light enough for **resource-constrained mobile hardware**, with no internet connection or server-side inference required.

## Key Features

- **Landmark-based input**: MediaPipe Holistic extracts hand, pose, and facial keypoints, which greatly reduces input dimensionality compared to raw RGB video.
- **Spatio-Temporal 1D-CNN**: spatial embedding (kernel size 1) and temporal motion modelling (kernel size 3) are factorized into separate stages.
- **No recurrent layers**: avoiding GRU/LSTM keeps the model parallelizable and tolerant of 8-bit quantization.
- **PyTorch → TensorFlow Lite pipeline**: conversion with `ai-edge-torch` and 8-bit post-training quantization (about 75% smaller on disk).
- **Confidence thresholding**: predictions are shown only above a minimum confidence, which keeps perceived accuracy high in real-time use.
- **Two front ends**: a Flutter (Dart) mobile app and a Flask web app, both built on the same trained model.

## How It Works

```
Video frames ──► MediaPipe Holistic ──► 147 features × 30 frames ──► Spatio-Temporal 1D-CNN ──► 100 word classes
                  (landmark extraction)      (147, 30) tensor            (PyTorch → TFLite int8)
```

1. **Landmark extraction**: each video frame is processed with MediaPipe Holistic to produce 147 landmark features (hand, pose, and relevant facial keypoints), collected over a fixed window of 30 consecutive frames.
2. **Spatio-temporal classification**: the `(147, 30)` tensor is passed through the 1D-CNN to produce a probability distribution over 100 word classes.
3. **Deployment**: the trained PyTorch model is converted to a quantized TensorFlow Lite model for offline inference. At inference time the model outputs 100 logits. The argmax gives the predicted word and a softmax over the logits gives a confidence percentage.

## Model Architecture

<p align="center">
  <img src="assets/architecture.png" alt="Architecture of the Spatio-Temporal 1D-CNN" width="100%">
  <br>
  <em>Figure 1: Spatial embedding across the 147 landmark features, temporal modelling across the 30-frame window, global average pooling, and a dropout-regularized classification head.</em>
</p>

| Stage | Layer | Shape | Purpose |
|---|---|---|---|
| Input | Landmark tensor | 147 × 30 | 147 features per frame, 30 frames |
| Spatial embedding | Conv1d (k=1) + BatchNorm + ReLU | 147 → 64 channels | Learn relationships between landmarks within each frame |
| Temporal modelling | Conv1d (k=3, pad=1) + BatchNorm + ReLU | 64 → 128 channels | Learn motion across groups of 3 consecutive frames |
| Reduction | AdaptiveAvgPool1d(1) + Flatten | 128 | Average over the 30-frame timeline |
| Regularization | Dropout (p = 0.5) | 128 | Reduce overfitting |
| Classification | Linear | 128 → 100 | Output logits for 100 classes |

**Why not GRU/LSTM?** Recurrent layers lose accuracy substantially under post-training quantization, and they process sequences step by step, so they cannot exploit multi-core mobile CPUs. 1D convolutions parallelize across filters and quantize well.

**Why global average pooling instead of Flatten?** It keeps the parameter count low and gives a more generalizable fully connected input. Motion is already encoded per frame by the temporal convolution.

### Training

- **Loss**: cross-entropy (softmax applied implicitly)
- **Optimizers compared**: Adam and SGD
- **Regularization**: batch normalization after each convolution and dropout (p = 0.5) before the classifier
- **Early stopping**: based on validation loss, restoring the best checkpoint
- **Epochs**: 200

The first baseline, without batch normalization or dropout, plateaued at about 27–28% accuracy. Adding both regularizers produced a substantial improvement.

## Results

| Model / Optimizer | Train Acc. | Val. Acc. | Val. AUC | Final Train Loss |
|---|---|---|---|---|
| Baseline (no BN / dropout) | ~27–28% | ~27–28% | – | stagnated |
| Refined, **Adam** | ~73% | ~62% | ~98% | < 1.0 |
| Refined, **SGD** | ~66% | ~62% | ~97–98% | ~1.2 |

<p align="center">
  <img src="assets/training_curves.png" alt="Training loss, training/validation accuracy, and validation AUC over 200 epochs (Adam)" width="100%">
  <br>
  <em>Figure 2: Training loss, training/validation accuracy, and validation AUC of the refined model trained with Adam over 200 epochs.</em>
</p>

<p align="center">
  <img src="assets/confusion_matrix.png" alt="Focused confusion matrix across 92 active classes" width="60%">
  <br>
  <em>Figure 3: Focused confusion matrix (recall) across the 92 classes that received at least one prediction during validation.</em>
</p>

**Highlights**

- Adam converged faster and more smoothly than SGD, though both reached a similar validation accuracy ceiling.
- The high AUC alongside moderate accuracy indicates the model ranks the correct class highly even when its top-1 prediction is wrong.
- The confusion matrix (92 of 100 classes received at least one prediction in validation) shows a clear diagonal. It also shows consistent confusion between signs with similar hand shapes or trajectories, and a few classes with little or no correct predictions.
- The remaining train/validation gap is attributed mainly to **dataset size**, not model capacity.

## Model Conversion & Quantization

1. The trained PyTorch checkpoint (`.pth`) is traced with a dummy tensor using Google's [`ai-edge-torch`](https://github.com/google-ai-edge/ai-edge-torch).
2. Channel layout is handled automatically: PyTorch `Conv1d` expects `[Batch, Channels, Length]`, while TFLite executes `[Batch, Time, Channels]`. Transpose ops are inserted around the spatial convolution.
3. Weights (including the classifier) are quantized from float32 to **int8** via post-training quantization.
4. The graph is serialized to a single FlatBuffer `.tflite` file with no Python dependencies.

## Project Structure

> ⚠️ Update this section to match your repository layout.

```
ASLive/
├── data/               # Landmark sequences / dataset (or instructions to obtain it)
├── training/           # PyTorch model, training, and evaluation scripts
├── conversion/         # PyTorch → TFLite conversion and quantization
├── models/             # Trained .pth and quantized .tflite models
├── backend/            # Flask web application and HTTP inference endpoint
├── mobile/             # Flutter (Dart) mobile application
├── assets/             # README images (architecture, training curves, confusion matrix)
├── docs/               # Paper
└── README.md
```

## Getting Started

> ⚠️ The commands below are templates. Replace file names and paths with those in your repository.

### Prerequisites

- Python 3.10+
- PyTorch
- MediaPipe
- `ai-edge-torch` (for TFLite conversion)
- Flask (for the web app)
- Flutter SDK (for the mobile app)

### Installation

```bash
git clone https://github.com/<your-username>/ASLive.git
cd ASLive
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Train the model

```bash
python training/train.py --optimizer adam --epochs 200
```

### Convert to quantized TensorFlow Lite

```bash
python conversion/convert_to_tflite.py --checkpoint models/model.pth --output models/model_int8.tflite
```

### Run the web app

```bash
cd backend
python app.py
# then open http://localhost:5000
```

### Run the Flutter app

```bash
cd mobile
flutter pub get
flutter run
```

## Known Limitations

- **Limited dataset**: few labelled sequences per class and limited signer diversity. This is the main factor behind the ~62% validation accuracy.
- **On-device deployment is only partially validated**: integrating MediaPipe Holistic's landmark extraction directly inside the Android environment could not be completed in the project timeline. The converted model was evaluated through simulation and offline evaluation, not fully demonstrated on physical hardware.
- **Delivered as Flutter + Flask**: to work around the above, the system is served through a Flutter app and a Flask web app rather than a single native, fully offline Android application.
- **Word-level only**: the model recognizes isolated words, not continuous signing or sentences.

## Future Work

- [ ] Complete on-device integration of MediaPipe Holistic and the quantized TFLite model in Android; benchmark latency and battery impact on low-end devices
- [ ] Expand the dataset: more samples per class and more diverse signers, backgrounds, and recording conditions
- [ ] Add data augmentation (temporal jittering, landmark noise injection)
- [ ] Run a broader hyperparameter search and try additional regularization
- [ ] Extend the vocabulary beyond 100 words and evaluate scalability
- [ ] Add multimodal output such as text-to-speech, including possible ASL-to-Nepali translation

## Authors

- **Abhinab Badal**
- **Binayak Dhungana**
- **Prinshav Kandel**
- **Aaryan Khadka**

Department of Computer Science and Engineering, Kathmandu University, Dhulikhel, Kavre, Nepal.

## Acknowledgments

We thank our project supervisor, **Praynita Karki** (Assistant Professor, Department of Computer Science and Engineering), for her guidance, patience, and encouragement. We also thank the Department of Computer Science and Engineering, Kathmandu University, for the academic environment and resources provided for this semester project.

## References

- Amiruzzaman, S., et al. (2026). Bidirectional translation of ASL and English using machine vision and CNN and transformer networks. *MDPI Computers, 15*.
- Avina, V. D., et al. (2023). An AI-based framework for translating American Sign Language to English and vice versa. *Information, 14*(10), 569.
- Chavan, S., Yu, X., & Saniie, J. (2021). Convolutional neural network hand gesture recognition for American Sign Language. *IEEE EIT*, 217–221.
- Chen, C.-F. R., et al. (2021). Deep analysis of CNN-based spatio-temporal representations for action recognition. *CVPR*, 6165–6175.
- Fernandez, N., et al. (2026). A comparative study of CNN optimization methods for edge AI: Exploring the role of early exits. *arXiv:2604.14789*.
- Kimpinde, S. L., & Olukanmi, P. O. (2026). Efficient word-level sign language recognition using quantized spatiotemporal deep learning for low-power microcontrollers. *Algorithms, 19*(4), 248.
- Paneru, B., Paneru, B., & Poudyal, K. N. (2024). Advancing human-computer interaction: AI-driven translation of American Sign Language to Nepali using convolutional neural networks and text-to-speech conversion application. *Systems and Soft Computing, 6*, 200165.
- Tran, D., et al. (2018). A closer look at spatiotemporal convolutions for action recognition. *CVPR*, 6450–6459.
- Wu, J., et al. (2016). Quantized convolutional neural networks for mobile devices. *CVPR*, 4820–4828.

## Citation

If you use this work, please cite:

```bibtex
@misc{aslive2026,
  title  = {ASLive: Real-Time American Sign Language Translation -- A Spatio-Temporal 1D-CNN Approach to On-Device Word-Level Sign Language Recognition},
  author = {Badal, Abhinab and Dhungana, Binayak and Kandel, Prinshav and Khadka, Aaryan},
  year   = {2026},
  note   = {Department of Computer Science and Engineering, Kathmandu University}
}
```

## License

> Add your chosen license here (e.g., MIT) and include a `LICENSE` file in the repository.
