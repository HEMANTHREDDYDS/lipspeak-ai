# LipSpeak AI

**Visual Speech Recognition · Deep Learning · MLOps**

A visual speech recognition system that learns to recognise spoken sentences from silent video using spatiotemporal neural networks and position-aware sequence decoding.

Built with PyTorch, OpenCV and MediaPipe, with an end-to-end model lifecycle managed through MLflow and Databricks.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Databricks](https://img.shields.io/badge/Databricks-MLOps-FF3621?style=flat-square&logo=databricks&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Model_Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

![LipSpeak AI application home](docs/screenshots/application_home.webp)

---

## Overview

Most speech recognition systems rely on audio. I wanted to explore how much linguistic information could be recovered from visual speech alone, and what it would take to turn that research problem into a usable machine learning system.

LipSpeak AI started as a conventional CNN-LSTM architecture trained on a small subset of the GRID corpus. Early experiments exposed a number of challenges, particularly speaker generalisation, visually similar speech movements and character-level decoding errors.

Rather than simply increasing model complexity, I focused on improving the training data, introducing position-aware supervision and combining complementary decoding strategies.

The final system includes a frozen neural network, a reusable video inference pipeline, a registered MLflow model, a Databricks monitoring pipeline and an interactive application supporting both single-video and batch inference.

The project operates within the controlled vocabulary of the GRID corpus. It is not an unrestricted conversational lip-reading system.

## Results at a Glance

| Metric | Result |
|:---|---:|
| Processed video samples | 21,980 |
| Speakers | 22 |
| Held-out test samples | 1,000 |
| Word Error Rate | **11.35%** |
| Character Error Rate | **5.77%** |
| Word accuracy (1 − WER) | **88.65%** |
| Exact sentence accuracy | 49.50% |
| Relative validation WER reduction | **63.19%** |
| Trainable model parameters | 1.46M |
| Final checkpoint size | 5.6 MB |

The final evaluation was performed on a speaker excluded from both training and validation.

## Architecture

```mermaid
flowchart LR
    A[Silent Video] --> B[Face Landmarks]
    B --> C[Mouth ROI]
    C --> D[3D CNN]
    D --> E[BiLSTM]
    E --> F[CTC Head]
    E --> G[Temporal Attention]
    G --> H[Position Heads]
    F --> I[Hybrid Decoder]
    H --> I
    I --> J[Transcript]
```

The architecture separates visual feature extraction, temporal representation and linguistic decoding.

- **3D CNN:** learns spatial and temporal features from consecutive mouth frames.
- **Bidirectional LSTM:** captures contextual dependencies across the video sequence.
- **CTC head:** predicts variable-length character sequences without frame-level character alignment.
- **Temporal attention:** learns position-specific representations for the six sentence components.
- **Hybrid decoder:** combines character sequence scores with position-level predictions.

Each video is transformed into a normalised tensor of shape `B × 1 × 75 × 64 × 128`.

The final model contains 1,460,399 parameters.

![Deep learning pipeline](docs/screenshots/deep_learning_pipeline.webp)

## Engineering Decisions

### Speaker generalisation

The initial model was trained using four speakers. Although it learned meaningful visual speech representations, its performance on an unseen validation speaker was limited.

I expanded the training corpus to twenty speakers while retaining the original validation and test speakers. This allowed the subsequent experiments to be compared against a consistent evaluation split.

| Split | Videos | Speakers |
|:---|---:|---:|
| Training | 19,980 | 20 |
| Validation | 1,000 | 1 |
| Test | 1,000 | 1 |
| Total | 21,980 | 22 |

Twenty videos were excluded during preprocessing because they did not meet the extraction quality requirements.

![Dataset information](docs/screenshots/dataset_information.webp)

### Position-aware supervision

Error analysis showed that certain sentence positions, particularly letters, were considerably more difficult to recognise than others.

A character-only objective was not making sufficient use of the structured nature of GRID sentences.

I introduced six position-specific classification heads alongside the original CTC objective. Each head receives an attention-weighted temporal representation of the input sequence.

The training objective combines CTC and weighted position classification:

```text
L_total = L_ctc + 0.5 × L_position
```

Difficult sentence positions receive higher auxiliary loss weights.

This approach preserves character-level sequence learning while introducing more targeted supervision.

### Hybrid decoding

The final decoder combines CTC sequence likelihood with position-level log probabilities.

```text
Score(y | x) = log P_ctc(y | x)
               + β × PositionScore(y | x)
```

The position score weight was selected using validation data.

Candidate sentences are restricted to the GRID grammar, which reduces invalid outputs and allows the two prediction heads to contribute complementary information.

## Model Development

The system evolved through three experimental stages.

| Experiment | Key Change | Validation WER | Validation CER | Sentence Accuracy |
|:---|:---|---:|---:|---:|
| V1 | Initial CNN-BiLSTM baseline with grammar decoding | 34.05% | 25.17% | 7.30% |
| V2 | Expanded speaker coverage and model optimisation | 12.92% | **7.65%** | 42.60% |
| V3 | Position-aware attention and hybrid decoding | **12.53%** | 7.88% | **44.60%** |

![Model Evolution](docs/screenshots/model_evolution.webp)

The largest improvement came from expanding speaker coverage. The final architecture introduced a smaller additional improvement in WER and sentence accuracy through targeted supervision and hybrid decoding, while CER was slightly higher than V2.

Across the complete development process, validation WER decreased by 63.19% relative to the initial baseline.

## Evaluation

The final checkpoint and decoder configuration were frozen before evaluation on the held-out test speaker.

### Decoder comparison

| Decoding Strategy | Test WER |
|:---|---:|
| CTC greedy | 13.43% |
| Grammar-constrained beam search | 12.12% |
| Position classification | 11.58% |
| Hybrid CTC-position decoding | **11.35%** |

![Decoder Comparison](docs/evaluation/decoder_comparison.png)

The hybrid decoder produced the lowest observed test WER. However, the improvement over position-only decoding was relatively small and should not be interpreted as conclusive evidence of superiority across different speakers.

### Position-level performance

![Position Accuracy](docs/evaluation/position_accuracy.png)

Letters remain one of the more challenging sentence components because multiple speech sounds can produce similar visible mouth movements.

### Error distribution

![Error Distribution](docs/evaluation/error_distribution.png)

### Validation vs test

![Validation vs Test](docs/evaluation/validation_vs_test.png)

### Statistical uncertainty

| Metric | Estimate | 95% Bootstrap CI |
|:---|---:|:---|
| WER | 11.35% | 10.53–12.17% |
| CER | 5.77% | 5.29–6.26% |
| Sentence accuracy | 49.50% | 46.40–52.60% |

These intervals describe uncertainty across samples from the held-out speaker, rather than generalisation across the wider speaker population.

Additional evaluation results are available in [`docs/evaluation`](docs/evaluation).

## Application

The inference pipeline is exposed through an interactive Streamlit application deployed on Databricks Apps.

### Single-video inference

Upload a video, extract its mouth region and generate a transcript using the frozen V3 model.

The application also exposes alternative decoder predictions, position-level probabilities and processing latency.

![Single Inference](docs/screenshots/single_inference.webp)

In the example above, the video `bbar4p.mpg` is transcribed as **"bin blue at r four please"**, with 100% lip detection, a grammar-valid sentence and 1,138 ms processing time on Databricks CPU.

### Prediction inspection

Individual word predictions can be inspected alongside the position-head probabilities.

These probabilities are useful for examining model behaviour but are not calibrated confidence estimates.

![Word Predictions](docs/screenshots/word_predictions.webp)

For this example, all six position heads agree with the final transcript. The letter position has the lowest head probability (86.21%), consistent with letters being the hardest sentence component.

Each prediction, including alternative decoder outputs, preprocessing details, processing latency and warnings, can be downloaded as JSON.

### Batch inference

The application supports multiple video uploads, independent file validation, individual error handling and downloadable prediction results.

![Batch Upload](docs/screenshots/batch_upload.webp)

![Batch Inference](docs/screenshots/batch_results.webp)

In this batch of 10 videos (3.79 MB), all 10 were processed successfully with 100% grammar-valid output and 100% lip detection, in 11.20 s total.

Results can be exported in CSV and JSON formats for downstream analysis.

![Export Results](docs/screenshots/batch_export.webp)

## MLOps and Deployment

A major objective of this project was to move beyond model experimentation and build a reproducible deployment workflow.

```mermaid
flowchart TD
    A[Training and Evaluation] --> B[MLflow Experiments]
    B --> C[Frozen Model]
    C --> D[Unity Catalog Model Registry]
    C --> E[Artifact Volume]
    E --> F[Databricks Apps]
    A --> G[Evaluation Reports]
    G --> H[Bronze Delta Tables]
    H --> I[Silver Validation]
    I --> J[Gold Aggregations]
    J --> K[Monitoring Dashboard]
    L[Scheduled Workflow] --> H
    L --> I
    L --> J
```

### Model lifecycle

- Experiment tracking and checkpoint management with MLflow.
- Frozen model configuration and SHA-256 checkpoint verification.
- Model registration in Unity Catalog.
- Versioned deployment artifacts.
- CPU-based inference through Databricks Apps.

The registered MLflow model provides tensor-based inference. The Streamlit application loads the verified deployment package from a Unity Catalog volume.

### Evaluation monitoring

Evaluation artifacts are ingested into Delta tables using a Bronze, Silver and Gold architecture.

The pipeline validates incoming records, calculates aggregate performance metrics and exposes them through a Databricks SQL dashboard.

A scheduled Databricks workflow orchestrates report ingestion and monitoring table refreshes.

Monitoring currently operates on offline evaluation snapshots rather than live inference telemetry.

![MLOps and Limitations](docs/screenshots/mlops_and_limitations.webp)

## Inference Performance

| Environment | Mean Processing Time |
|:---|---:|
| Local Apple Silicon MPS | ~265 ms |
| Local CPU | ~272 ms |
| Databricks cloud CPU | ~1.11 s |
| Batched tensor inference and decoding | ~14 ms |

Video preprocessing accounts for a substantial proportion of cloud processing time.

The tensor-only benchmark excludes video decoding and mouth extraction. Application pipeline measurements exclude browser upload and network latency.

### Cloud batch latency

Measured in the deployed Databricks App on a batch of 10 videos:

| Minimum | Median | Mean | P95 | Maximum |
|---:|---:|---:|---:|---:|
| 1,081.82 ms | 1,103.47 ms | 1,118.71 ms | 1,180.70 ms | 1,188.59 ms |

### Application testing

| Test | Observed Result |
|:---|:---|
| Valid cloud video processing | 20/20 successful |
| Local-to-cloud prediction agreement | 18/20 |
| Invalid video rejection | 4/4 |
| Additional unseen speaker | 10 videos |
| Additional unseen speaker WER | 6.67% |

The unseen-speaker experiment was a small smoke test using filename-derived references, not a comprehensive generalisation benchmark.

Two local-to-cloud prediction differences remain unresolved.

## Repository

```text
lipspeak-ai/
│
├── lipspeak/             # Training, models and decoding
├── production/           # Video inference pipeline
├── backend/              # FastAPI interface
├── databricks_app_v5/    # Streamlit cloud application
├── databricks_notebooks/ # Databricks MLflow, registry and Delta pipelines
├── mlops/                # Model packaging and deployment
├── configs/              # Experiment configurations
├── testing/              # Application evaluation utilities
├── docs/
│   ├── evaluation/       # Metrics and evaluation figures
│   ├── model/            # Model metadata and tokenizers
│   └── screenshots/      # Application demonstrations
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Environment

The original development environment uses Python 3.11 on macOS with Apple Silicon.

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
```

The local dependency file reflects the development environment. Installation on a clean environment and other operating systems has not yet been fully verified.

Cloud-specific dependencies are maintained separately in `databricks_app_v5/requirements.txt`.

### Dataset

This project uses the [GRID Audio-Visual Speech Corpus](https://zenodo.org/records/3625687).

Dataset download utilities are provided in the `lipspeak` package.

```bash
python -m lipspeak.download --help
```

Access and use the dataset according to its original research terms.

### Model artifacts

Local inference requires the following artifacts:

```text
models/
├── final/
│   ├── lipspeak_v3_final.pt
│   ├── model_manifest.json
│   ├── tokenizer.json
│   └── position_tokenizer.json
└── pretrained/
    └── face_landmarker.task
```

Model binaries are excluded from the repository pending redistribution review. Configuration and tokenizer metadata are available in `docs/model`.

### Run inference

Once the required model artifacts are available:

```bash
python -m production.predictor \
    --video path/to/video.mpg \
    --device auto
```

### Run the API

```bash
uvicorn backend.main:app \
    --host 127.0.0.1 \
    --port 8000
```

API documentation is available at `http://127.0.0.1:8000/docs`.

## Technical Stack

| Layer | Technologies |
|:---|:---|
| Deep learning | PyTorch, 3D CNN, BiLSTM, CTC, Attention |
| Computer vision | OpenCV, MediaPipe |
| Data processing | NumPy, Pandas, PyArrow |
| Evaluation | JiWER, Scikit-learn |
| Experiment tracking | MLflow |
| Data platform | Databricks, Delta Lake, Unity Catalog |
| Deployment | Databricks Apps, Streamlit |
| API | FastAPI |
| Development | Python, VS Code, Apple Silicon MPS |

## Limitations and Next Steps

The current system is designed around the controlled GRID grammar, which contains 51 words arranged into six sentence positions.

The results should therefore not be interpreted as performance on unrestricted speech.

Other limitations include limited held-out speaker coverage, uncalibrated prediction probabilities, incomplete local-to-cloud parity and outstanding application security checks. Mixed-batch recovery and unsupported-format rejection have not been fully verified.

The most meaningful next step would be to move towards open-vocabulary recognition using larger and more diverse audio-visual datasets, followed by transformer-based temporal modelling and self-supervised visual speech representations.

## References

- Cooke et al. — An Audio-Visual Corpus for Speech Perception and Automatic Speech Recognition.
- Graves et al. — Connectionist Temporal Classification.
- Assael et al. — LipNet: End-to-End Sentence-Level Lipreading.
- [PyTorch](https://pytorch.org/docs/)
- [MediaPipe](https://ai.google.dev/edge/mediapipe)
- [MLflow](https://mlflow.org/docs/)
- [Databricks](https://docs.databricks.com/)

## Data Usage

The GRID corpus and third-party assets remain subject to their respective usage and licensing terms.

Raw video data, model binaries, private credentials and local experiment artifacts are not included in this repository.

---

**Hemanth Kumar Reddy**

Applied Machine Learning · Computer Vision · MLOps
