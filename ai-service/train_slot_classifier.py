"""Train a separate MobileNetV3-small or EfficientNet-B0 slot classifier."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from slot_classifier import (
    build_classifier_model,
    load_slot_checkpoint,
    preprocess_crop,
)


CLASS_NAMES = ["VACANT", "OCCUPIED"]


class LabeledSlotCrops(Dataset):
    def __init__(self, entries, image_size):
        self.entries = entries
        self.image_size = image_size

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, label = self.entries[index]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Unreadable training crop: {path}")
        return preprocess_crop(image, self.image_size), label


def split_samples(data_dir, seed):
    data_dir = Path(data_dir)
    manifest = data_dir / "manifest.jsonl"
    if not manifest.is_file():
        raise ValueError(
            f"Manual sample manifest not found: {manifest}. "
            "Collect samples with collect_slot_samples.py so split groups are recorded."
        )

    session_groups = {}
    sample_paths = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            path = (data_dir / item["path"]).resolve()
            session_id = str(item["session_id"])
            label = str(item["label"]).upper()
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid sample manifest row {line_number}: {exc}") from exc
        if label not in ("VACANT", "OCCUPIED") or not session_id:
            raise ValueError(f"Invalid label/session at manifest row {line_number}.")
        if not path.is_file():
            raise FileNotFoundError(f"Sample listed in manifest is missing: {path}")
        label_index = 0 if label == "VACANT" else 1
        session_groups.setdefault(session_id, []).append((path, label_index))
        sample_paths.add(path)

    disk_paths = {
        path.resolve()
        for label in ("vacant", "occupied")
        for pattern in ("*.jpg", "*.jpeg")
        for path in (data_dir / label).glob(pattern)
    }
    untracked = disk_paths - sample_paths
    if untracked:
        raise ValueError(
            f"{len(untracked)} crop(s) lack session metadata. Recollect them with "
            "the current collector or add valid manifest entries."
        )

    entries = [item for group in session_groups.values() for item in group]
    counts = Counter(label for _path, label in entries)
    if counts[0] < 5 or counts[1] < 5:
        raise ValueError(
            "Need at least 5 manually labeled crops per class; found "
            f"VACANT={counts[0]}, OCCUPIED={counts[1]}."
        )
    if len(session_groups) < 3:
        raise ValueError(
            "Need at least 3 distinct collection sessions to create train, "
            "validation, and held-out test splits without session leakage. "
            "Run the collector in separate sessions with both labels represented."
        )

    sessions = list(session_groups)
    generator = random.Random(seed)
    for _attempt in range(500):
        generator.shuffle(sessions)
        test_count = max(1, round(len(sessions) * 0.15))
        validation_count = max(1, round(len(sessions) * 0.15))
        if test_count + validation_count >= len(sessions):
            test_count = validation_count = 1
        test_sessions = sessions[:test_count]
        validation_sessions = sessions[test_count:test_count + validation_count]
        train_sessions = sessions[test_count + validation_count:]
        splits = [
            [entry for session in group for entry in session_groups[session]]
            for group in (train_sessions, validation_sessions, test_sessions)
        ]
        if all({label for _path, label in split} == {0, 1} for split in splits):
            for split in splits:
                generator.shuffle(split)
            print("Sessions: " + ", ".join(
                f"train={len(train_sessions)}" if i == 0 else
                f"validation={len(validation_sessions)}" if i == 1 else
                f"test={len(test_sessions)}"
                for i in range(3)
            ))
            return (*splits, {"vacant": counts[0], "occupied": counts[1]})
    raise ValueError(
        "Could not make class-complete train/validation/test splits by session. "
        "Collect more separate sessions with both VACANT and OCCUPIED slots."
    )


def evaluate_accuracy(model, loader, device):
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu()
            correct += int((predictions == labels).sum())
            total += len(labels)
    return correct / max(total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).with_name("dataset") / "slot_samples")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("models") / "slot_classifier.pt")
    parser.add_argument("--architecture", choices=("mobilenet_v3_small", "efficientnet_b0"),
                        default="mobilenet_v3_small")
    parser.add_argument(
        "--initial-checkpoint", type=Path,
        default=None,
        help="Start from an existing parking classifier checkpoint.",
    )
    parser.add_argument("--pretrained", action="store_true",
                        help="Download torchvision ImageNet weights for transfer learning.")
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--confidence-threshold", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        parser.error("epochs, batch-size, and image-size must be positive")
    if not 0.5 <= args.confidence_threshold <= 1.0:
        parser.error("confidence-threshold must be between 0.5 and 1.0")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    train_entries, validation_entries, test_entries, counts = split_samples(
        args.data_dir, args.seed
    )
    print(f"Manual target-camera samples by class: {counts}")
    print(
        f"Train={len(train_entries)} validation={len(validation_entries)} "
        f"test={len(test_entries)}"
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Training device: {device}; architecture: {args.architecture}")

    train_loader = DataLoader(
        LabeledSlotCrops(train_entries, args.image_size),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    validation_loader = DataLoader(
        LabeledSlotCrops(validation_entries, args.image_size),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )
    test_loader = DataLoader(
        LabeledSlotCrops(test_entries, args.image_size),
        batch_size=args.batch_size, shuffle=False, num_workers=0,
    )
    model = build_classifier_model(
        args.architecture, num_classes=len(CLASS_NAMES), pretrained=args.pretrained
    )
    initial_checkpoint = args.initial_checkpoint
    if (initial_checkpoint is None
            and args.architecture == "mobilenet_v3_small"):
        default_initial = Path(__file__).with_name("models") / "cnr_slot_classifier.pt"
        if default_initial.is_file():
            initial_checkpoint = default_initial
    if initial_checkpoint is not None:
        initial = load_slot_checkpoint(initial_checkpoint)
        if (initial.get("architecture") != args.architecture
                or initial.get("class_names") != CLASS_NAMES):
            raise ValueError(
                "Initial checkpoint architecture/classes do not match the "
                "selected training model."
            )
        model.load_state_dict(initial["state_dict"])
        print(f"Fine-tuning initialization: {initial_checkpoint}")
    if args.freeze_backbone:
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
    model.to(device)

    train_counts = Counter(label for _, label in train_entries)
    class_weights = torch.tensor([
        len(train_entries) / (2 * train_counts[index]) for index in range(2)
    ], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )

    best_accuracy = -1.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach().cpu()) * len(labels)

        model.eval()
        accuracy = evaluate_accuracy(model, validation_loader, device)
        mean_loss = train_loss / max(len(train_entries), 1)
        print(
            f"epoch {epoch:03d}/{args.epochs}: "
            f"train_loss={mean_loss:.4f} validation_accuracy={accuracy:.3f}"
        )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()
    test_accuracy = evaluate_accuracy(model, test_loader, device)
    print(f"Held-out session test accuracy: {test_accuracy:.3f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "architecture": args.architecture,
        "class_names": CLASS_NAMES,
        "image_size": args.image_size,
        "confidence_threshold": args.confidence_threshold,
        "state_dict": best_state,
        "validation_accuracy": float(best_accuracy),
        "test_accuracy": float(test_accuracy),
        "manual_sample_counts": counts,
        "seed": args.seed,
    }, args.output)
    print(f"Best validation accuracy: {best_accuracy:.3f}")
    print(f"Saved slot classifier: {args.output}")
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
