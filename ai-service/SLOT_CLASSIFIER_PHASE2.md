# Per-slot classification engine (Phase 2)

## What is implemented

- `slot_crops.py` keeps slot IDs and makes perspective rectifications for convex
  quadrilaterals. Other polygons use a masked bounding crop. It validates the
  input frame and rejects coordinates outside it.
- `slot_classifier.py` loads MobileNetV3-Small checkpoints, applies the
  checkpoint's image size and the same ImageNet normalization used in training,
  and returns `OCCUPIED` / `VACANT` / `UNKNOWN` predictions.
- `parking_detection.py` uses the CNR MobileNet checkpoint by default for all
  14 saved slots. The generic COCO detector remains independent and does not
  affect occupancy. Three confident votes in the existing five-frame window
  are required; low-confidence, mixed, and geometry-misaligned observations
  remain `UNKNOWN`. API and WebSocket payloads map `VACANT` to `AVAILABLE`.
- `SMARTPARKING_SLOT_CLASSIFIER` or `--slot-classifier PATH` selects a
  different checkpoint. The API runner uses the same environment setting.
- `collect_slot_samples.py` lets a person review a live slot crop and label it
  using `O` or `V`. No YOLO result is used to create a label. Exact duplicate
  crops are rejected, conflicting labels are reported, writes are validated
  and atomic. The JSONL manifest records manual provenance and a collection
  session ID so train/validation/test splitting can keep sessions together.
- `train_slot_classifier.py` is separate from live inference. It supports
  MobileNetV3-Small (default) and EfficientNet-B0; pretrained ImageNet weights
  are opt-in (`--pretrained`). Target training starts from the local CNR
  MobileNet checkpoint by default and holds out complete collection sessions.

## Crop validation performed

The current `parking_slots.json` contains P01-P14 at 1920x1080. The evaluator
uses those coordinates and the existing perspective crop routine on each source
frame. An unlabeled CNR checkpoint prediction sheet is at
`debug/slot_classifier_evaluation/frame_03_contact_sheet.jpg`; its JSON report
explicitly records that no target labels or accuracy are available. The saved
frame is a selected-camera capture showing a parking image on a display, so it
is not a substitute for a fresh physical-lot validation capture.

## Model and dataset assessment

`models/cnr_slot_classifier.pt` is a MobileNetV3-Small checkpoint with 224x224
input, ImageNet mean/std normalization, and class order `[VACANT, OCCUPIED]`.
It loads and runs on all 14 target-camera crops. Its recorded CNR validation
accuracy is not target-camera accuracy. The existing target sample folders are
empty, so occupancy accuracy cannot be reported and the model must be treated
as a baseline pending manual target-camera labels.

PKLot provides individually cropped parking-space occupancy images across
three lots/views and is a reasonable initial warm-up dataset
([dataset paper](https://www.sciencedirect.com/science/article/pii/S0957417415001086),
[maintainer page](https://web.inf.ufpr.br/luizoliveira/research-interests/pklot/)).
CNRPark+EXT provides labeled vacant/occupied parking-space patches
([dataset site](https://cnrpark.it/)). Both datasets can help initialize a
slot classifier, but camera angle, crop geometry, weather, display artifacts,
and local parking appearance differ from this camera. Fine-tuning and
validation on manually labeled target-camera samples are required. The code
does not download either dataset.

## Commands

Run crop previews against the five saved camera frames (from repository root):

```bash
ai-service/.venv311/bin/python ai-service/slot_crop_diagnostics.py \
  --input-dir ai-service/debug/camera_20261116_035222 \
  --output-dir ai-service/debug/slot_crop_validation_14

ai-service/.venv311/bin/python ai-service/slot_crop_diagnostics.py \
  --input-dir ai-service/debug/camera_20261116_035222 \
  --slots ai-service/debug/slots_16_historical.json \
  --output-dir ai-service/debug/slot_crop_validation_16
```

Collect samples using the 14-slot geometry (review each highlighted crop and
press the correct label key). Run at least three separate sessions, with both
classes represented in each session, to enable session-disjoint training,
validation, and held-out test splits:

```bash
cd ai-service
.venv311/bin/python collect_slot_samples.py
```

Keyboard: `N` / `P` selects the next / previous slot, `O` saves OCCUPIED, `V`
saves VACANT, `Q` quits. Collection requires a person to see the camera view
and approve each label.

Train only after collecting enough samples in at least three sessions. The
trainer uses complete sessions for train/validation/test and initializes from
the CNR MobileNet checkpoint. It does not fetch weights:

```bash
cd ai-service
.venv311/bin/python train_slot_classifier.py \
  --data-dir dataset/slot_samples \
  --output models/slot_classifier.pt \
  --architecture mobilenet_v3_small \
  --initial-checkpoint models/cnr_slot_classifier.pt
```

Evaluate an existing checkpoint on a saved camera frame. This reports
predictions and creates a contact sheet; it does not claim accuracy without
labels:

```bash
cd ai-service
.venv311/bin/python evaluate_slot_classifier.py \
  debug/camera_20261116_035222/frame_03.jpg
```

Launch the live API or CLI with a chosen checkpoint:

```bash
cd ai-service
.venv311/bin/python parking_detection.py \
  --slot-classifier models/slot_classifier.pt
```

The default checkpoint is `models/cnr_slot_classifier.pt`; set
`SMARTPARKING_SLOT_CLASSIFIER` to use a target-fine-tuned model.

## Verification and remaining work

The existing CNR checkpoint initially failed the safe PyTorch loader because
its validation accuracy metadata was stored as a NumPy scalar. The loader now
allowlists only the NumPy scalar/dtype globals needed by this checkpoint while
keeping `weights_only=True`; both checkpoint architecture and target-crop
inference were verified. The live selected-camera capture could not return a
frame in this run, so the contact sheet uses an archived selected-camera frame.
No manually labeled target samples exist. Collect labels and run the
session-disjoint training workflow before treating the checkpoint as accurate
for this camera.
