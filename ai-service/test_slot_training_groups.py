"""Tests for session-disjoint target-camera training splits."""

import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from train_slot_classifier import split_samples


class SlotTrainingGroupTests(unittest.TestCase):
    def test_train_validation_test_keep_collection_sessions_disjoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = []
            for session in ("session-a", "session-b", "session-c"):
                for label in ("vacant", "occupied"):
                    for sample_number in range(2):
                        filename = f"{session}_{label}_{sample_number}.jpg"
                        path = root / label / filename
                        path.parent.mkdir(parents=True, exist_ok=True)
                        self.assertTrue(cv2.imwrite(
                            str(path), np.full((24, 32, 3), 80, dtype=np.uint8)
                        ))
                        entries.append({
                            "path": f"{label}/{filename}",
                            "session_id": session,
                            "label": label.upper(),
                        })
            (root / "manifest.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in entries),
                encoding="utf-8",
            )

            train, validation, test, counts = split_samples(root, seed=7)
            session_sets = [
                {path.stem.split("_")[0] for path, _label in split}
                for split in (train, validation, test)
            ]
            self.assertEqual(counts, {"vacant": 6, "occupied": 6})
            self.assertFalse(session_sets[0] & session_sets[1])
            self.assertFalse(session_sets[0] & session_sets[2])
            self.assertFalse(session_sets[1] & session_sets[2])
            self.assertEqual([len(split) for split in (train, validation, test)],
                             [4, 4, 4])

    def test_missing_manifest_fails_instead_of_randomly_splitting(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "manifest not found"):
                split_samples(Path(directory), seed=7)


if __name__ == "__main__":
    unittest.main()
