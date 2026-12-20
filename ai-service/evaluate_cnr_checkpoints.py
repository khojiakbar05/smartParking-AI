from pathlib import Path
from collections import Counter

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from slot_classifier import build_classifier_model, preprocess_crop

ROOT = Path(__file__).parent
PATCHES = ROOT / "dataset/CNR-EXT/PATCHES"
TEST_LABELS = ROOT / "dataset/CNR-EXT/LABELS/test.txt"

MODELS = [
    ROOT / "models/cnr_slot_classifier.pt",
    ROOT / "models/cnr_slot_classifier_v2.pt",
]

CLASS_NAMES = ["VACANT", "OCCUPIED"]
BATCH_SIZE = 64


class TestDataset(Dataset):
    def __init__(self):
        self.entries = []

        for line in TEST_LABELS.read_text().splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue

            path, label = parts
            if label not in ("0", "1"):
                continue

            image_path = PATCHES / path
            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            self.entries.append((image_path, int(label)))

        print("Test samples:", len(self.entries))
        print("Distribution:", dict(Counter(y for _, y in self.entries)))

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, label = self.entries[index]
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read: {path}")

        return preprocess_crop(image, 224), label


def calculate_metrics(confusion):
    results = []

    for i in range(2):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)

        results.append((precision, recall, f1))

    accuracy = np.trace(confusion) / confusion.sum()
    macro_f1 = np.mean([x[2] for x in results])
    balanced_accuracy = np.mean([x[1] for x in results])

    return accuracy, macro_f1, balanced_accuracy, results


def evaluate(checkpoint_path, loader, device):
    checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

    print(f"\n{'=' * 60}")
    print("MODEL:", checkpoint_path.name)
    print("Architecture:", checkpoint["architecture"])
    print("Classes:", checkpoint["class_names"])
    print("Validation accuracy:", checkpoint.get("validation_accuracy"))
    print("Validation macro F1:", checkpoint.get("validation_macro_f1"))

    if checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Unexpected class order!")

    model = build_classifier_model(
        checkpoint["architecture"],
        num_classes=2,
        pretrained=False,
    )

    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()

    confusion = np.zeros((2, 2), dtype=np.int64)
    threshold = float(checkpoint.get("confidence_threshold", 0.75))

    unknown = 0
    accepted_correct = 0
    accepted_total = 0
    total_confidence = 0.0
    total = 0

    with torch.inference_mode():
        for batch_images, labels in loader:
            batch_images = batch_images.to(device)
            labels = labels.to(device)

            logits = model(batch_images)
            probabilities = torch.softmax(logits, dim=1)

            confidences, predictions = probabilities.max(dim=1)

            total_confidence += confidences.sum().item()
            total += len(labels)

            for actual, predicted, confidence in zip(
                labels.cpu().tolist(),
                predictions.cpu().tolist(),
                confidences.cpu().tolist(),
            ):
                confusion[actual, predicted] += 1

                if confidence >= threshold:
                    accepted_total += 1
                    if actual == predicted:
                        accepted_correct += 1
                else:
                    unknown += 1

    accuracy, macro_f1, balanced, metrics = calculate_metrics(confusion)

    print("\n--- TEST RESULTS ---")
    print(f"Accuracy:          {accuracy:.6f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1:          {macro_f1:.6f}")
    print(f"Balanced accuracy: {balanced:.6f}")
    print(f"Mean confidence:   {total_confidence / total:.4f}")

    for i, name in enumerate(CLASS_NAMES):
        p, r, f = metrics[i]
        print(
            f"{name}: Precision={p:.4f} "
            f"Recall={r:.4f} F1={f:.4f}"
        )

    print("\nConfusion Matrix")
    print("Rows=Actual, Columns=Predicted")
    print("                 VACANT  OCCUPIED")
    print(f"VACANT           {confusion[0,0]:7d} {confusion[0,1]:9d}")
    print(f"OCCUPIED         {confusion[1,0]:7d} {confusion[1,1]:9d}")

    print("\n--- CONFIDENCE GATE ---")
    print("Threshold:", threshold)
    print("Accepted:", accepted_total)
    print("Unknown:", unknown)
    print(f"Coverage: {accepted_total / total * 100:.2f}%")

    if accepted_total:
        print(
            "Accepted accuracy:",
            f"{accepted_correct / accepted_total * 100:.2f}%"
        )

    return accuracy, macro_f1


def main():
    if not TEST_LABELS.is_file():
        raise FileNotFoundError(TEST_LABELS)

    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    dataset = TestDataset()
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    results = {}

    for path in MODELS:
        if not path.is_file():
            raise FileNotFoundError(path)

        results[path.name] = evaluate(path, loader, device)

    print("\n" + "=" * 60)
    print("FINAL MODEL COMPARISON")

    for name, (accuracy, f1) in results.items():
        print(
            f"{name}: Accuracy={accuracy:.4f} "
            f"Macro F1={f1:.4f}"
        )


if __name__ == "__main__":
    main()
