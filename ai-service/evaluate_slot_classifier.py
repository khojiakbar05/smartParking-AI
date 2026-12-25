"""Create an unlabeled target-camera slot-classifier contact sheet."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from parking_logic import build_slot_masks, load_slots
from slot_classifier import SlotStatus, TorchSlotClassifier
from slot_crops import crop_slots


BASE_DIR = Path(__file__).resolve().parent


def _display_status(status):
    return "AVAILABLE" if status == SlotStatus.VACANT else status.value


def build_contact_sheet(frame, crops, predictions):
    columns = 4
    card_width, card_height = 360, 250
    sheet_width = columns * card_width
    source_height = int(round(frame.shape[0] * sheet_width / frame.shape[1]))
    header_height = source_height + 62
    rows = (len(crops) + columns - 1) // columns
    sheet = np.full((header_height + rows * card_height,
                     sheet_width, 3), 245, dtype=np.uint8)

    source = cv2.resize(frame, (sheet_width, source_height),
                        interpolation=cv2.INTER_AREA)
    sheet[62:header_height, :, :] = source
    cv2.putText(sheet, "Original camera frame with slot IDs",
                (16, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (20, 20, 20), 2, cv2.LINE_AA)

    for index, crop in enumerate(crops):
        prediction = predictions[crop.slot_id]
        row, column = divmod(index, columns)
        x0 = column * card_width
        y0 = header_height + row * card_height
        status = _display_status(prediction.status)
        color = ((0, 150, 0) if status == "AVAILABLE" else
                 (0, 0, 210) if status == "OCCUPIED" else (0, 150, 200))
        cv2.rectangle(sheet, (x0 + 5, y0 + 5),
                      (x0 + card_width - 5, y0 + card_height - 5),
                      (210, 210, 210), 1)
        cv2.putText(sheet, f"{crop.slot_id}  {status}  "
                    f"confidence={prediction.confidence:.1%}",
                    (x0 + 16, y0 + 31), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, color, 2, cv2.LINE_AA)
        target_width = card_width - 32
        target_height = card_height - 60
        height, width = crop.image.shape[:2]
        scale = min(target_width / width, target_height / height)
        resized = cv2.resize(
            crop.image,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        x = x0 + (card_width - resized.shape[1]) // 2
        y = y0 + 42 + (target_height - resized.shape[0]) // 2
        sheet[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        cv2.putText(sheet, f"crop method: {crop.method}",
                    (x0 + 16, y0 + card_height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (70, 70, 70), 1, cv2.LINE_AA)
    return sheet


def evaluate_frame(frame_path, slots_path, checkpoint_path, output_path):
    frame_path = Path(frame_path)
    frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Could not read camera frame: {frame_path}")
    source_width, source_height, definitions = load_slots(slots_path)
    masks = build_slot_masks(
        definitions, (source_width, source_height),
        (frame.shape[1], frame.shape[0]),
    )
    crops = crop_slots(frame, masks, perspective=True)
    classifier = TorchSlotClassifier(checkpoint_path, device="cpu")
    predictions = classifier.classify_batch(crops)

    overlay = frame.copy()
    for slot in masks:
        prediction = predictions[slot.slot_id]
        color = ((0, 180, 0) if prediction.status == SlotStatus.VACANT else
                 (0, 0, 220) if prediction.status == SlotStatus.OCCUPIED else
                 (0, 180, 220))
        cv2.polylines(overlay, [slot.points], True, color, 4, cv2.LINE_AA)
        center = np.mean(slot.points, axis=0).astype(int)
        label = f"{slot.slot_id} {_display_status(prediction.status)} "
        cv2.putText(overlay, label, tuple(center), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, color, 2, cv2.LINE_AA)

    sheet = build_contact_sheet(overlay, crops, predictions)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), sheet,
                       [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write contact sheet: {output_path}")

    rows = []
    for crop in crops:
        prediction = predictions[crop.slot_id]
        rows.append({
            "slot_id": crop.slot_id,
            "status": _display_status(prediction.status),
            "confidence": float(prediction.confidence),
            "crop_method": crop.method,
            "crop_width": int(crop.image.shape[1]),
            "crop_height": int(crop.image.shape[0]),
        })
    report_path = output_path.with_suffix(".json")
    report_path.write_text(json.dumps({
        "frame": str(frame_path),
        "slots": str(slots_path),
        "checkpoint": str(checkpoint_path),
        "architecture": classifier.architecture,
        "class_names": classifier.class_names,
        "image_size": classifier.image_size,
        "confidence_threshold": classifier.confidence_threshold,
        "target_labels_available": False,
        "accuracy_computed": False,
        "predictions": rows,
    }, indent=2) + "\n", encoding="utf-8")
    return output_path, report_path, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frame", type=Path)
    parser.add_argument("--slots", type=Path, default=BASE_DIR / "parking_slots.json")
    parser.add_argument(
        "--checkpoint", type=Path,
        default=BASE_DIR / "models" / "cnr_slot_classifier.pt",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Contact-sheet JPEG path (defaults under debug/slot_classifier_evaluation).",
    )
    args = parser.parse_args()
    output = args.output or (
        BASE_DIR / "debug" / "slot_classifier_evaluation" /
        f"{args.frame.stem}_contact_sheet.jpg"
    )
    sheet, report, rows = evaluate_frame(
        args.frame, args.slots, args.checkpoint, output
    )
    print(f"Contact sheet: {sheet}")
    print(f"Prediction report (no accuracy; no labels): {report}")
    for item in rows:
        print(f"{item['slot_id']}: {item['status']} "
              f"confidence={item['confidence']:.3f}")


if __name__ == "__main__":
    main()
