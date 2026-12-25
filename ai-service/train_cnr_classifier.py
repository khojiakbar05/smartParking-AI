"""Train MobileNetV3-Small on the CNR-EXT parking dataset."""

import argparse
from html import parser
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from slot_classifier import build_classifier_model, preprocess_crop


CLASS_NAMES = ["VACANT", "OCCUPIED"]


class CNRParkingDataset(Dataset):
    def __init__(self, label_file, patches_dir, image_size):
        self.patches_dir = Path(patches_dir)
        self.image_size = image_size
        self.entries = []

        with open(label_file, "r") as file:
            for line in file:
                parts = line.strip().split()

                if len(parts) != 2:
                    continue

                relative_path, label = parts
                if label not in ("0", "1"):
                    raise ValueError(f"Invalid label: {label}")

                image_path = self.patches_dir / relative_path

                if not image_path.is_file():
                    raise FileNotFoundError(image_path)

                self.entries.append((image_path, int(label)))

        if not self.entries:
            raise ValueError(f"No samples found in {label_file}")

        print(
            f"{Path(label_file).name}: "
            f"{len(self.entries)} images, "
            f"classes={dict(Counter(y for _, y in self.entries))}"
        )

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, label = self.entries[index]

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)

        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")

        return preprocess_crop(image, self.image_size), label


def evaluate(model, loader, device, criterion):
    model.eval()

    total_loss = 0.0
    confusion = np.zeros((2, 2), dtype=np.int64)

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            predictions = logits.argmax(dim=1)

            total_loss += loss.item() * len(labels)

            for actual, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy()
            ):
                confusion[int(actual), int(predicted)] += 1

    accuracy = np.trace(confusion) / max(confusion.sum(), 1)

    precision = []
    recall = []
    f1_scores = []

    for i in range(2):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp

        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-12)

        precision.append(p)
        recall.append(r)
        f1_scores.append(f1)

    return {
        "loss": total_loss / max(len(loader.dataset), 1),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1_scores,
        "macro_f1": float(np.mean(f1_scores)),
        "balanced_accuracy": float(np.mean(recall)),
        "confusion": confusion,
    }


def print_metrics(name, metrics):
    print(f"\n===== {name} RESULTS =====")
    print(f"Loss: {metrics['loss']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")

    for i, class_name in enumerate(CLASS_NAMES):
        print(
            f"{class_name}: "
            f"Precision={metrics['precision'][i]:.4f}, "
            f"Recall={metrics['recall'][i]:.4f}, "
            f"F1={metrics['f1'][i]:.4f}"
        )

    print("\nConfusion Matrix:")
    print("Rows = Actual, Columns = Predicted")
    print("              VACANT  OCCUPIED")
    print(f"VACANT       {metrics['confusion'][0, 0]:7d} "
          f"{metrics['confusion'][0, 1]:9d}")
    print(f"OCCUPIED     {metrics['confusion'][1, 0]:7d} "
          f"{metrics['confusion'][1, 1]:9d}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent / "dataset" / "CNR-EXT"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "models" / "cnr_slot_classifier.pt"
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--train-labels",
        type=str,
        default="train.txt",
    )
    parser.add_argument(
        "--val-labels",
        type=str,
        default="val.txt",
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch-size must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("===== CNR-EXT TRAINING =====")
    print("Device:", device)
    print("Architecture: MobileNetV3-Small")
    print("Pretrained:", args.pretrained)
    print("Classes:", CLASS_NAMES)

    label_dir = args.dataset / "LABELS"
    patches_dir = args.dataset / "PATCHES"
    train_labels_path = label_dir / args.train_labels
    val_labels_path = label_dir / args.val_labels
    test_labels_path = label_dir / "test.txt"

    for split_name, label_path in (
        ("training", train_labels_path),
        ("validation", val_labels_path),
        ("test", test_labels_path),
    ):
        if not label_path.is_file():
            parser.error(
                f"The {split_name} label file does not exist: {label_path}"
            )

    custom_splits = (
        args.train_labels != "train.txt" or args.val_labels != "val.txt"
    )
    original_checkpoint = (
        Path(__file__).parent / "models" / "cnr_slot_classifier.pt"
    )
    if custom_splits and args.output.resolve() == original_checkpoint.resolve():
        parser.error(
            "Custom train/validation splits require a separate --output path; "
            f"refusing to overwrite {original_checkpoint}"
        )

    train_dataset = CNRParkingDataset(
        train_labels_path, patches_dir, args.image_size
    )
    val_dataset = CNRParkingDataset(
        val_labels_path, patches_dir, args.image_size
    )
    test_dataset = CNRParkingDataset(
        test_labels_path, patches_dir, args.image_size
    )

    def print_class_distribution(name, dataset):
        counts = Counter(label for _, label in dataset.entries)
        print(f"\n{name} samples: {len(dataset)}")
        print(f"  VACANT: {counts.get(0, 0)}")
        print(f"  OCCUPIED: {counts.get(1, 0)}")

    print("\n===== DATASET CONFIGURATION =====")
    print("Train labels:", train_labels_path.name)
    print("Validation labels:", val_labels_path.name)
    print("Test labels:", test_labels_path.name)
    print_class_distribution("Train", train_dataset)
    print_class_distribution("Validation", val_dataset)
    print_class_distribution("Test", test_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = build_classifier_model(
        "mobilenet_v3_small",
        num_classes=2,
        pretrained=args.pretrained,
    ).to(device)

    train_counts = Counter(label for _, label in train_dataset.entries)

    class_weights = torch.tensor(
        [
            len(train_dataset) / (2 * train_counts[i])
            for i in range(2)
        ],
        dtype=torch.float32,
        device=device,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.01,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_macro_f1 = -1.0
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for batch_index, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)

            if (batch_index + 1) % 500 == 0:
                print(
                    f"Epoch {epoch}: "
                    f"{batch_index + 1}/{len(train_loader)} batches"
                )

        train_loss = total_loss / len(train_dataset)

        val_metrics = evaluate(
            model, val_loader, device, criterion
        )

        scheduler.step(val_metrics["macro_f1"])

        print(
            f"\nEpoch {epoch}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            args.output.parent.mkdir(parents=True, exist_ok=True)

            torch.save({
                "format_version": 1,
                "architecture": "mobilenet_v3_small",
                "class_names": CLASS_NAMES,
                "image_size": args.image_size,
                "confidence_threshold": 0.75,
                "state_dict": best_state,
                "validation_accuracy": float(val_metrics["accuracy"]),
                "validation_macro_f1": float(best_macro_f1),
                "seed": args.seed,
            }, args.output)

            print("Best model saved:", args.output)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a model.")

    # Test is evaluated only after model selection is complete.
    model.load_state_dict(best_state)

    test_metrics = evaluate(
        model, test_loader, device, criterion
    )

    print_metrics("FINAL TEST", test_metrics)

    print("\n===== TRAINING COMPLETED =====")
    print("Best validation Macro F1:", round(best_macro_f1, 4))
    print("Model:", args.output)


if __name__ == "__main__":
    main()
