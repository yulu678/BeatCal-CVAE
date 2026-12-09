from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .models.classifier import ECGClassifier
from .utils import choose_device, seed_everything


class ArrayDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        self.signals = signals
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = torch.from_numpy(np.asarray(self.signals[index], dtype=np.float32).copy()).unsqueeze(0)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)
        return signal, label


def _stratified_subset(labels: np.ndarray, fraction: float, rng: np.random.Generator) -> np.ndarray:
    selected = []
    for label in (0, 1):
        candidates = np.flatnonzero(labels == label)
        number = max(1, int(round(len(candidates) * fraction)))
        selected.extend(rng.choice(candidates, number, replace=False).tolist())
    rng.shuffle(selected)
    return np.asarray(selected, dtype=int)


def _record_stratified_subset(
    labels: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    selected_groups: list[str] = []
    for label in (0, 1):
        label_groups = np.unique(groups[labels == label])
        number = max(1, int(round(len(label_groups) * fraction)))
        selected_groups.extend(rng.choice(label_groups, number, replace=False).tolist())
    return np.flatnonzero(np.isin(groups, selected_groups))


def build_training_set(
    real_signals: np.ndarray,
    real_labels: np.ndarray,
    synthetic_af: np.ndarray,
    mode: str,
    low_real_fraction: float,
    seed: int,
    real_groups: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if mode.startswith("low_real"):
        indices = (
            _record_stratified_subset(real_labels, real_groups, low_real_fraction, rng)
            if real_groups is not None
            else _stratified_subset(real_labels, low_real_fraction, rng)
        )
        signals = np.asarray(real_signals[indices], dtype=np.float32)
        labels = np.asarray(real_labels[indices], dtype=np.int64)
    elif mode == "synthetic":
        normal = np.flatnonzero(real_labels == 0)
        number = min(len(normal), len(synthetic_af))
        normal = rng.choice(normal, number, replace=False)
        synthetic_indices = rng.choice(len(synthetic_af), number, replace=False)
        signals = np.concatenate(
            [np.asarray(real_signals[normal], dtype=np.float32), synthetic_af[synthetic_indices]], axis=0
        )
        labels = np.concatenate([np.zeros(number, dtype=np.int64), np.ones(number, dtype=np.int64)])
        order = rng.permutation(len(labels))
        return signals[order], labels[order]
    else:
        signals = np.asarray(real_signals, dtype=np.float32)
        labels = np.asarray(real_labels, dtype=np.int64)

    if mode in {"augmented", "low_real_augmented"}:
        number = min(len(synthetic_af), max(1, int(np.sum(labels == 1))))
        indices = rng.choice(len(synthetic_af), number, replace=False)
        signals = np.concatenate([signals, synthetic_af[indices]], axis=0)
        labels = np.concatenate([labels, np.ones(number, dtype=np.int64)])
    elif mode in {"real_oversampled", "low_real_oversampled"}:
        af_indices = np.flatnonzero(labels == 1)
        number = max(1, len(af_indices))
        repeated = rng.choice(af_indices, number, replace=True)
        signals = np.concatenate([signals, signals[repeated]], axis=0)
        labels = np.concatenate([labels, np.ones(number, dtype=np.int64)])
    order = rng.permutation(len(labels))
    return signals[order], labels[order]


@torch.no_grad()
def test_model(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    probabilities, labels = [], []
    for signal, label in loader:
        logits = model(signal.to(device))
        probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().tolist())
        labels.extend(label.numpy().tolist())
    y_true = np.asarray(labels)
    probability = np.asarray(probabilities)
    prediction = (probability >= 0.5).astype(int)
    tp = int(np.sum((prediction == 1) & (y_true == 1)))
    tn = int(np.sum((prediction == 0) & (y_true == 0)))
    fp = int(np.sum((prediction == 1) & (y_true == 0)))
    fn = int(np.sum((prediction == 0) & (y_true == 1)))
    return {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, average="macro")),
        "auroc": float(roc_auc_score(y_true, probability)),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
    }


def run_mode(args: argparse.Namespace, mode: str, device: torch.device) -> dict[str, float | int | str]:
    # Reset model/data-loader randomness so comparisons across modes are paired.
    seed_everything(args.seed)
    root = args.cinc_root
    real_train = np.load(root / "train" / "signals.npy", mmap_mode="r")
    real_labels = np.load(root / "train" / "labels.npy", mmap_mode="r")
    real_test = np.load(root / "test" / "signals.npy", mmap_mode="r")
    test_labels = np.load(root / "test" / "labels.npy", mmap_mode="r")
    synthetic_af = np.asarray(np.load(args.generated)["signals"], dtype=np.float32)
    groups = None
    metadata_path = root / "train" / "meta.jsonl"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as handle:
            groups = np.asarray([json.loads(line)["record"] for line in handle if line.strip()])
        if len(groups) != len(real_labels):
            raise RuntimeError("CinC metadata and labels have different lengths")
    train_signals, train_labels = build_training_set(
        real_train,
        np.asarray(real_labels),
        synthetic_af,
        mode,
        args.low_real_fraction,
        args.seed,
        groups,
    )
    train_loader = DataLoader(
        ArrayDataset(train_signals, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        ArrayDataset(real_test, np.asarray(test_labels)),
        batch_size=args.batch_size,
        shuffle=False,
    )
    model = ECGClassifier().to(device)
    counts = np.bincount(train_labels, minlength=2)
    class_weights = len(train_labels) / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    for _ in range(args.epochs):
        model.train()
        for signal_batch, label_batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(signal_batch.to(device))
            loss = criterion(logits, label_batch.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    result: dict[str, float | int | str] = test_model(model, test_loader, device)
    result.update(
        {
            "mode": mode,
            "seed": args.seed,
            "num_train": len(train_labels),
            "num_train_af": int(np.sum(train_labels == 1)),
            "num_train_normal": int(np.sum(train_labels == 0)),
            "num_test": len(test_labels),
        }
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TSTR and real-data augmentation experiment")
    parser.add_argument("--cinc-root", required=True, type=Path)
    parser.add_argument("--generated", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--mode",
        default="all",
        choices=[
            "all",
            "real",
            "synthetic",
            "augmented",
            "real_oversampled",
            "low_real",
            "low_real_augmented",
            "low_real_oversampled",
        ],
    )
    parser.add_argument("--low-real-fraction", type=float, default=0.10)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seed_everything(args.seed)
    device = choose_device(args.device)
    modes = (
        [
            "real",
            "synthetic",
            "augmented",
            "real_oversampled",
            "low_real",
            "low_real_augmented",
            "low_real_oversampled",
        ]
        if args.mode == "all"
        else [args.mode]
    )
    results = [run_mode(args, mode, device) for mode in modes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
