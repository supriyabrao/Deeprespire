from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import librosa
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(
    r"C:\Users\supri\Desktop\obstructive_a\LungBeat_DLBEA"
)

INFECTIOUS_ROOT = Path(r"D:\infectious")

OBSTRUCTIVE_CKPT = (
    PROJECT_ROOT / "models" / "cnn_bilstm" / "best_cnn_bilstm.pth"
)

PLEURAL_CKPT = (
    PROJECT_ROOT / "models" / "pleural" / "resnet18"
    / "best_resnet18_pleural.pth"
)

RESTRICTIVE_DIR = (
    PROJECT_ROOT / "models" / "restrictive" / "BRACETS_ILD"
    / "ResNet18"
)

VASCULAR_CKPT = (
    PROJECT_ROOT / "models" / "vascular"
    / "vascular_resnet18_best.pth"
)

INFECTIOUS_CKPT = (
    INFECTIOUS_ROOT / "models" / "infectious_cnn_best.pth"
)

NEOPLASTIC_DIR = (
    PROJECT_ROOT / "models" / "neoplastic"
    / "groupaware_resnet18"
)

DEVICE = torch.device("cpu")


# ============================================================
# GENERIC HELPERS
# ============================================================

def load_checkpoint(model: nn.Module, path: Path) -> nn.Module:
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found:\n{path}"
        )

    obj = torch.load(path, map_location=DEVICE)

    if isinstance(obj, dict):
        for key in (
            "state_dict",
            "model_state_dict",
            "model",
        ):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break

    if not isinstance(obj, dict):
        raise TypeError(
            f"Invalid checkpoint format:\n{path}"
        )

    state = {}

    for key, value in obj.items():
        if not isinstance(value, torch.Tensor):
            continue

        new_key = (
            key[7:] if key.startswith("module.") else key
        )

        state[new_key] = value

    if not state:
        raise ValueError(
            f"Empty state_dict:\n{path}"
        )

    missing, unexpected = model.load_state_dict(
        state,
        strict=False
    )

    if missing or unexpected:
        raise RuntimeError(
            f"\nArchitecture mismatch:\n{path}\n"
            f"Missing keys: {missing[:10]}\n"
            f"Unexpected keys: {unexpected[:10]}"
        )

    return model.to(DEVICE).eval()


def load_audio(path: str | Path, sr: int) -> np.ndarray:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Audio file not found:\n{path}"
        )

    y, _ = librosa.load(
        str(path),
        sr=sr,
        mono=True
    )

    y = np.nan_to_num(
        y.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if y.size == 0:
        raise ValueError("Audio is empty.")

    return y


def fit_length(
    y: np.ndarray,
    target_samples: int
) -> np.ndarray:

    if len(y) < target_samples:
        y = np.pad(
            y,
            (0, target_samples - len(y)),
            mode="constant"
        )

    return y[:target_samples]


def make_logmel(
    y: np.ndarray,
    sr: int,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    fmin: float | None = None,
    fmax: float | None = None
) -> np.ndarray:

    kwargs = {
        "y": y,
        "sr": sr,
        "n_fft": n_fft,
        "hop_length": hop_length,
        "n_mels": n_mels,
        "power": 2.0
    }

    if fmin is not None:
        kwargs["fmin"] = fmin

    if fmax is not None:
        kwargs["fmax"] = fmax

    mel = librosa.feature.melspectrogram(**kwargs)

    logmel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    return logmel.astype(np.float32)


def minmax_normalize(
    x: np.ndarray
) -> np.ndarray:

    xmin = float(x.min())
    xmax = float(x.max())

    return (
        (x - xmin)
        / (xmax - xmin + 1e-8)
    ).astype(np.float32)


def predict(
    model: nn.Module,
    x: torch.Tensor
) -> np.ndarray:

    with torch.no_grad():
        logits = model(
            x.to(DEVICE)
        )

        return torch.softmax(
            logits,
            dim=1
        ).cpu().numpy()[0]


def make_result(
    model_name: str,
    classes: list[str],
    probabilities: np.ndarray,
    extra: Dict[str, Any] | None = None
) -> Dict[str, Any]:

    index = int(
        np.argmax(probabilities)
    )

    result = {
        "model": model_name,
        "classes": classes,
        "probabilities": {
            cls: round(
                float(prob) * 100.0,
                4
            )
            for cls, prob in zip(
                classes,
                probabilities
            )
        },
        "prediction": classes[index],
        "confidence_percent": round(
            float(probabilities[index]) * 100.0,
            4
        )
    }

    if extra:
        result.update(extra)

    return result


# ============================================================
# 1. OBSTRUCTIVE CNN-BiLSTM
# Input: 1 x 128 x 128
# ============================================================

class ObstructiveCNNBiLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(
            input_size=2048,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.dropout = nn.Dropout(0.3)

        self.fc = nn.Linear(
            256,
            3
        )

    def forward(self, x):

        x = self.cnn(x)

        batch, channels, height, width = x.shape

        x = x.permute(
            0, 3, 1, 2
        ).contiguous()

        x = x.view(
            batch,
            width,
            channels * height
        )

        x, _ = self.lstm(x)

        x = x[:, -1, :]

        x = self.dropout(x)

        return self.fc(x)


def run_obstructive(
    wav_path: str | Path
) -> Dict[str, Any]:

    y = load_audio(
        wav_path,
        16000
    )

    feature = make_logmel(
        y,
        sr=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=128
    )

    if feature.shape[1] < 128:

        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 128 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :128]

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).unsqueeze(0).float()

    model = load_checkpoint(
        ObstructiveCNNBiLSTM(),
        OBSTRUCTIVE_CKPT
    )

    probabilities = predict(
        model,
        x
    )

    return make_result(
        "CNN-BiLSTM",
        [
            "Healthy",
            "Asthma",
            "COPD"
        ],
        probabilities,
        {
            "feature_shape": [128, 128]
        }
    )


# ============================================================
# 2. PLEURAL RESNET18
# Input: 3 x 128 x 63
# ============================================================

def build_pleural_model():

    model = models.resnet18(
        weights=None
    )

    model.fc = nn.Sequential(
        nn.Dropout(
            p=0.4
        ),
        nn.Linear(
            model.fc.in_features,
            2
        )
    )

    return model


def run_pleural(
    wav_path: str | Path
) -> Dict[str, Any]:

    y = load_audio(
        wav_path,
        16000
    )

    y = fit_length(
        y,
        32000
    )

    feature = make_logmel(
        y,
        sr=16000,
        n_fft=1024,
        hop_length=512,
        n_mels=128
    )

    if feature.shape[1] < 63:

        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 63 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :63]

    mean = float(
        feature.mean()
    )

    std = float(
        feature.std()
    )

    if std < 1e-8:
        feature = feature - mean
    else:
        feature = (
            feature - mean
        ) / std

    feature = np.stack(
        [
            feature,
            feature,
            feature
        ],
        axis=0
    )

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).float()

    model = load_checkpoint(
        build_pleural_model(),
        PLEURAL_CKPT
    )

    probabilities = predict(
        model,
        x
    )

    return make_result(
        "ResNet18",
        [
            "Normal",
            "Pleural_abnormality"
        ],
        probabilities,
        {
            "feature_shape": [128, 63]
        }
    )


# ============================================================
# 3. RESTRICTIVE / ILD CUSTOM RESNET18
# 5-FOLD ENSEMBLE
# Input: 1 x 64 x 126
# ============================================================

class ILDBasicBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):

        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(
            out_channels
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(
            out_channels
        )

        if (
            stride != 1
            or in_channels != out_channels
        ):

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(
                    out_channels
                )
            )

        else:
            self.shortcut = nn.Identity()

    def forward(self, x):

        identity = self.shortcut(x)

        out = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        out = self.bn2(
            self.conv2(out)
        )

        out = out + identity

        return self.relu(out)


class ILDResNet18(nn.Module):

    def __init__(self):

        super().__init__()

        self.in_channels = 64

        self.conv1 = nn.Conv2d(
            1,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(
            64
        )

        self.relu = nn.ReLU(
            inplace=True
        )

        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.layer1 = self.make_layer(
            64,
            2,
            1
        )

        self.layer2 = self.make_layer(
            128,
            2,
            2
        )

        self.layer3 = self.make_layer(
            256,
            2,
            2
        )

        self.layer4 = self.make_layer(
            512,
            2,
            2
        )

        self.avgpool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.fc = nn.Linear(
            512,
            2
        )

    def make_layer(
        self,
        out_channels,
        blocks,
        stride
    ):

        layers = [
            ILDBasicBlock(
                self.in_channels,
                out_channels,
                stride
            )
        ]

        self.in_channels = out_channels

        for _ in range(
            1,
            blocks
        ):

            layers.append(
                ILDBasicBlock(
                    self.in_channels,
                    out_channels,
                    1
                )
            )

        return nn.Sequential(
            *layers
        )

    def forward(self, x):

        x = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)

        x = torch.flatten(
            x,
            1
        )

        return self.fc(x)


def run_ild(
    wav_path: str | Path
) -> Dict[str, Any]:

    y = load_audio(
        wav_path,
        4000
    )

    y = fit_length(
        y,
        8000
    )

    feature = make_logmel(
        y,
        sr=4000,
        n_fft=256,
        hop_length=64,
        n_mels=64,
        fmin=50,
        fmax=1800
    )

    if feature.shape[1] < 126:

        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 126 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :126]

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).unsqueeze(0).float()

    fold_probabilities = []

    for fold in range(
        1,
        6
    ):

        checkpoint = (
            RESTRICTIVE_DIR
            / f"fold_{fold}_best.pth"
        )

        model = load_checkpoint(
            ILDResNet18(),
            checkpoint
        )

        fold_probabilities.append(
            predict(
                model,
                x
            )
        )

    probabilities = np.mean(
        np.stack(
            fold_probabilities
        ),
        axis=0
    )

    return make_result(
        "Custom ResNet18",
        [
            "Healthy",
            "ILD"
        ],
        probabilities,
        {
            "feature_shape": [64, 126],
            "ensemble":
                "5-fold mean probability",
            "fold_count": 5
        }
    )


# ============================================================
# 4. VASCULAR RESNET18
# Input: 1 x 128 x 37
# ============================================================

def build_vascular_model():

    model = models.resnet18(
        weights=None
    )

    model.conv1 = nn.Conv2d(
        1,
        64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    return model


def run_vascular(
    wav_path: str | Path
) -> Dict[str, Any]:

    y = load_audio(
        wav_path,
        2000
    )

    y = fit_length(
        y,
        2312
    )

    feature = make_logmel(
        y,
        sr=2000,
        n_fft=256,
        hop_length=64,
        n_mels=128,
        fmin=20,
        fmax=1000
    )

    if feature.shape[1] < 37:

        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 37 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :37]

    feature = minmax_normalize(
        feature
    )

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).unsqueeze(0).float()

    model = load_checkpoint(
        build_vascular_model(),
        VASCULAR_CKPT
    )

    probabilities = predict(
        model,
        x
    )

    return make_result(
        "ResNet18",
        [
            "Healthy",
            "Pulmonary_Hypertension"
        ],
        probabilities,
        {
            "feature_shape": [128, 37],
            "source_samples_used": 2312
        }
    )


# ============================================================
# 5. INFECTIOUS CNN
# Input: 1 x 128 x 626
# ============================================================

class InfectiousCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                1, 32,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                128, 256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(
                (1, 1)
            )
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(
                0.5
            ),

            nn.Linear(
                256,
                128
            ),

            nn.ReLU(),

            nn.Dropout(
                0.3
            ),

            nn.Linear(
                128,
                3
            )
        )

    def forward(self, x):

        x = self.features(x)

        return self.classifier(x)


def run_infectious(
    wav_path: str | Path
) -> Dict[str, Any]:

    y = load_audio(
        wav_path,
        16000
    )

    y = fit_length(
        y,
        160000
    )

    feature = make_logmel(
        y,
        sr=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=128,
        fmin=20,
        fmax=8000
    )

    feature = minmax_normalize(
        feature
    )

    if feature.shape[1] < 626:

        feature = np.pad(
            feature,
            (
                (0, 0),
                (0, 626 - feature.shape[1])
            ),
            mode="constant"
        )

    feature = feature[:, :626]

    x = torch.from_numpy(
        feature
    ).unsqueeze(0).unsqueeze(0).float()

    model = load_checkpoint(
        InfectiousCNN(),
        INFECTIOUS_CKPT
    )

    probabilities = predict(
        model,
        x
    )

    return make_result(
        "CNN",
        [
            "Healthy",
            "Pneumonia",
            "COVID-19"
        ],
        probabilities,
        {
            "feature_shape": [128, 626]
        }
    )


# ============================================================
# 6. NEOPLASTIC
# 5-FOLD GROUP-AWARE RESNET18
# INPUT: CSI IMAGE
# ============================================================

NEOPLASTIC_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(
            (224, 224)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[
                0.485,
                0.456,
                0.406
            ],
            std=[
                0.229,
                0.224,
                0.225
            ]
        )
    ]
)


def build_neoplastic_model():

    model = models.resnet18(
        weights=None
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    model.fc = nn.Linear(
        model.fc.in_features,
        2
    )

    return model


def run_neoplastic(
    image_path: str | Path
) -> Dict[str, Any]:

    image_path = Path(
        image_path
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"CSI image not found:\n"
            f"{image_path}"
        )

    image = Image.open(
        image_path
    ).convert("RGB")

    x = NEOPLASTIC_TRANSFORM(
        image
    ).unsqueeze(0)

    fold_probabilities = []

    for fold in range(
        1,
        6
    ):

        checkpoint = (
            NEOPLASTIC_DIR
            / f"resnet18_groupaware_fold{fold}.pth"
        )

        model = load_checkpoint(
            build_neoplastic_model(),
            checkpoint
        )

        fold_probabilities.append(
            predict(
                model,
                x
            )
        )

    probabilities = np.mean(
        np.stack(
            fold_probabilities
        ),
        axis=0
    )

    return make_result(
        "ResNet18 Group-Aware",
        [
            "Normal",
            "Neoplastic"
        ],
        probabilities,
        {
            "ensemble":
                "5-fold mean probability",
            "fold_count": 5,
            "input_type":
                "CSI image"
        }
    )


# ============================================================
# MAIN REPORT
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "LungBeat DLBEA "
            "multi-specialist classifier"
        )
    )

    parser.add_argument(
        "--wav",
        required=True,
        help="Input lung WAV file"
    )

    parser.add_argument(
        "--neoplastic-image",
        default=None,
        help=(
            "Optional CSI image for "
            "Neoplastic specialist"
        )
    )

    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional JSON output path"
    )

    args = parser.parse_args()

    report = {
        "system":
            "LungBeat DLBEA Final "
            "Multi-Specialist Classifier",
        "device": "cpu",
        "input": {
            "wav": str(
                Path(args.wav).resolve()
            ),
            "neoplastic_image":
                (
                    str(
                        Path(
                            args.neoplastic_image
                        ).resolve()
                    )
                    if args.neoplastic_image
                    else None
                )
        },
        "branches": {}
    }

    branches = [
        (
            "obstructive",
            run_obstructive
        ),
        (
            "pleural",
            run_pleural
        ),
        (
            "restrictive_ild",
            run_ild
        ),
        (
            "vascular",
            run_vascular
        ),
        (
            "infectious",
            run_infectious
        )
    ]

    for name, function in branches:

        try:

            report["branches"][name] = (
                function(
                    args.wav
                )
            )

        except Exception as error:

            report["branches"][name] = {
                "status": "ERROR",
                "error": str(error)
            }

    if args.neoplastic_image:

        try:

            report["branches"]["neoplastic"] = (
                run_neoplastic(
                    args.neoplastic_image
                )
            )

        except Exception as error:

            report["branches"]["neoplastic"] = {
                "status": "ERROR",
                "error": str(error)
            }

    else:

        report["branches"]["neoplastic"] = {
            "status": "NOT_RUN",
            "reason":
                "Neoplastic specialist requires "
                "a CSI image."
        }

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    if args.json_out:

        output_path = Path(
            args.json_out
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        output_path.write_text(
            json.dumps(
                report,
                indent=2
            ),
            encoding="utf-8"
        )

        print(
            f"\nJSON saved to:\n"
            f"{output_path.resolve()}"
        )


if __name__ == "__main__":
    main()