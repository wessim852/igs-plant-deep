# Plant Classification with EfficientNet-B3 + SupCon

This project combines a 39-class plant classifier with a disease-centric object detector. The classifier uses an ImageNet-pretrained EfficientNet-B3 and supervised contrastive learning (SupCon), while the YOLO11s detector localizes visible symptoms across 12 disease categories.

## Pipeline

```mermaid
flowchart LR
    A[Data Collection] --> B[Data Cleaning / Duplicate Removal]
    B --> C[Group-Safe Train / Val / Test Split]
    C --> D[Preprocessing & Augmentation]
    D --> E[SupCon Pretraining<br/>10 epochs]
    E --> F[Classifier Head Training<br/>5 epochs]
    F --> G[Full Fine-Tuning<br/>15 epochs]
    G --> H[Evaluation]
    H --> I[Plant Prediction]
    classDef nature fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20,stroke-width:1px; class A,B,C,D,E,F,G,H,I nature;
```

Images from the same source observation are kept in one split to reduce leakage between training, validation, and testing. Images are resized by their longest side, padded to `380 × 380`, normalized with ImageNet statistics, and augmented during training.

## Model Architecture

```mermaid
flowchart LR
    A[Input<br/>380 × 380] --> B[EfficientNet-B3<br/>Backbone]
    B --> C[Global Average<br/>Pooling]
    C --> D[Dropout]
    D --> E[Classification<br/>Head]
    E --> F[Softmax]
    F --> G[39 Plant<br/>Classes]
    classDef nature fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20,stroke-width:1px; class A,B,C,D,E,F,G nature;
```

SupCon pretraining uses class-balanced batches with multiple same-class positives to train the EfficientNet-B3 backbone and a temporary projection head. The projection head is then removed; the classifier is trained first with the backbone frozen and subsequently fine-tuned end to end.

## Training Strategy

| Phase | Epochs | Backbone | Objective |
|---|---:|---|---|
| SupCon Pretraining | 10 | Trainable | Supervised Contrastive Loss |
| Classifier Head | 5 | Frozen | Cross-Entropy |
| Fine-Tuning | 15 | Trainable | Cross-Entropy |

## Disease Detection

The retained detector uses pretrained YOLO11s weights at `640 × 640`. Crop-specific labels are mapped to 12 disease categories, while healthy images serve as negative examples. Training combines full images with object-centric crops and coverage-preserving hard sampling.

```mermaid
flowchart LR
    A[YOLO Annotations] --> B[Disease-Centric Mapping]
    B --> C[Leakage-Safe Splits]
    C --> D[Object-Centric Crops]
    D --> E[Coverage-Hard Training]
    E --> F[Disease Boxes and Labels]
    classDef nature fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20,stroke-width:1px; class A,B,C,D,E,F nature;
```

The detection classes are powdery mildew, early blight, late blight, leaf spot, bacterial leaf spot, Phytophthora blight, leaf rust, stem rust, stripe rust, Septoria leaf blotch, Fusarium head blight, and downy mildew.

The class-organized disease dataset is available on [Hugging Face](https://huggingface.co/datasets/f4m1/disease-detection).

## Evaluation

Classification is evaluated with accuracy, macro F1, macro recall, Top-3 accuracy, and a confusion matrix. Detection is evaluated with precision, recall, mAP@50, mAP@50–95, per-class metrics, and a confusion matrix.

## Results

Classifier values are from the final validation and test evaluation.

| Model | Validation Macro F1 | Test Accuracy | Test Macro F1 | Test Macro Recall | Test Top-3 |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B3 V7 SupCon + CE | 93.35% | 93.15% | 92.95% | 93.07% | 98.14% |

Detector values are from the retained model's standard-NMS test evaluation.

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| YOLO11s coverage-hard | 67.43% | 60.50% | 62.77% | 46.13% |

## Tech Stack

Python, PyTorch, torchvision, Albumentations, Ultralytics YOLO, scikit-learn, SAHI, FiftyOne, and Hugging Face.

## Repository Structure

```text
.
├── src/
│   ├── data/                    # Metadata, deduplication, and grouped splits
│   └── training/                # Classifier preprocessing, training, and evaluation
├── disease-detection/
│   ├── prepare-data/            # Disease label remapping and negative preparation
│   └── training/                # Object crops, hard sampling, training, and evaluation
├── splits/                      # Tracked classifier split manifests
├── tests/                       # Deterministic unit tests
└── requirements.txt
```
