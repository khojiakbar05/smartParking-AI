
"""Thread-safe bridge between the camera pipeline and API clients."""

import copy
import logging
import threading
from datetime import UTC, datetime
from queue import Empty, Full, Queue

import cv2

from parking_detection import (
    configured_slot_classifier_path,
    run as run_parking_pipeline,
)

logger = logging.getLogger(__name__)


class ParkingPipelineService:
    """Own one background pipeline and publish only its real observations."""

    def __init__(self, runner=None, slot_classifier_path=None):
        self._runner = runner or run_parking_pipeline
        self._slot_classifier_path = configured_slot_classifier_path(
            slot_classifier_path
        )
        self._lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)
        self._latest_frame_jpeg = None
        self._frame_sequence = 0
        self._stop_event = threading.Event()
        self._thread = None
        self._subscribers = set()
        self._snapshot = None
        self._last_signature = None
        self._state = "stopped"
        self._camera_status = "disconnected"
        self._error = None
        self._state_changed_at = None

    @staticmethod
    def _now():
        return datetime.now(UTC).isoformat(
            timespec="milliseconds"
        )

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return

            self._stop_event = threading.Event()
            self._state = "starting"
            self._camera_status = "starting"
            self._error = None
            self._state_changed_at = self._now()
            self._latest_frame_jpeg = None
            self._frame_condition.notify_all()

            self._thread = threading.Thread(
                target=self._run,
                name="smartparking-api-pipeline",
                daemon=True,
            )
            self._thread.start()

    def _run(self):
        try:
            result = self._runner(
                slot_classifier_path=self._slot_classifier_path,
                stop_event=self._stop_event,
                on_update=self.publish,
                on_state=self._set_state,
                on_camera_state=self._set_camera_status,
                on_frame=self.publish_frame,
                preview=False,
            )

            if self._stop_event.is_set():
                return

            with self._lock:
                if self._state == "error":
                    return

            self._set_state(
                "error",
                f"Parking pipeline stopped unexpectedly. Exit code: {result}"
            )

        except Exception as exc:
            logger.exception("Parking pipeline worker failed")
            self._set_state(
                "error",
                f"{type(exc).__name__}: {exc}"
            )  

    @staticmethod
    def _signature(snapshot):
        """Ignore per-frame timestamps and insignificant confidence jitter."""
        return (
            tuple(sorted(snapshot["summary"].items())),
            tuple(
                (
                    slot["slot_id"],
                    slot["status"],
                    None if slot["confidence"] is None
                    else round(slot["confidence"], 2),
                )
                for slot in snapshot["slots"]
            ),
            snapshot.get("status_source"),
        )

    def publish(self, snapshot):
        with self._lock:
            self._snapshot = copy.deepcopy(snapshot)

            signature = self._signature(snapshot)
            if signature == self._last_signature:
                return

            self._last_signature = signature

            event = copy.deepcopy(snapshot)
            event["type"] = "parking_status"

            for subscriber in tuple(self._subscribers):
                if subscriber.full():
                    try:
                        subscriber.get_nowait()
                    except Empty:
                        pass

                try:
                    subscriber.put_nowait(event)
                except Full:
                    logger.debug("Could not publish to subscriber")

    def _set_state(self, state, error=None):
        with self._lock:
            previous_state = self._state
            self._state = state
            self._error = error
            self._state_changed_at = self._now()

            if previous_state != state:
                self._frame_condition.notify_all()

            if previous_state != state:
                logger.info(
                    "Parking pipeline status: %s -> %s",
                    previous_state,
                    state,
                )

            if state == "error":
                event = {
                    "type": "pipeline_status",
                    "success": False,
                    "status": state,
                    "timestamp": self._state_changed_at,
                    "error": error,
                }

                for subscriber in tuple(self._subscribers):
                    if subscriber.full():
                        try:
                            subscriber.get_nowait()
                        except Empty:
                            pass

                    try:
                        subscriber.put_nowait(event)
                    except Full:
                        logger.debug("Could not publish pipeline error to subscriber")

    def _set_camera_status(self, camera_status):
        with self._lock:
            if self._camera_status == camera_status:
                return

            self._camera_status = camera_status

            logger.info(
                "Parking camera status: %s",
                camera_status,
            )

    def stop(self, timeout=15.0):
        with self._lock:
            thread = self._thread

            if thread is None:
                self._state = "stopped"
                self._camera_status = "disconnected"
                self._state_changed_at = self._now()
                self._frame_condition.notify_all()
                return

            self._state = "stopping"
            self._state_changed_at = self._now()
            self._stop_event.set()
            self._frame_condition.notify_all()

        if thread.is_alive():
            thread.join(timeout=timeout)

        with self._lock:
            if thread.is_alive():
                self._state = "error"
                self._error = (
                    "Pipeline shutdown timed out; camera release is pending."
                )
                self._state_changed_at = self._now()
                self._frame_condition.notify_all()

            elif self._state != "error":
                self._state = "stopped"
                self._camera_status = "disconnected"
                self._error = None
                self._state_changed_at = self._now()
                self._frame_condition.notify_all()

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._snapshot)

    def status(self):
        with self._lock:
            return {
                "pipeline_status": self._state,
                "camera_status": self._camera_status,
                "ready": (
                    self._snapshot is not None
                    and self._state == "running"
                ),
                "frame_ready": self._latest_frame_jpeg is not None,
                "last_update": (
                    self._snapshot or {}
                ).get("timestamp"),
                "state_changed_at": self._state_changed_at,
                "error": self._error,
            }

    def subscribe(self):
        subscriber = Queue(maxsize=1)

        with self._lock:
            self._subscribers.add(subscriber)
            snapshot = copy.deepcopy(self._snapshot)
            state = self._state
            error = self._error

        return subscriber, snapshot, state, error

    def unsubscribe(self, subscriber):
        with self._lock:
            self._subscribers.discard(subscriber)

    def publish_frame(self, frame):
        """Encode and publish the latest annotated camera frame."""
        try:
            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 80],
            )
        except cv2.error:
            logger.exception("Could not encode camera frame")
            return

        if not success:
            logger.warning("Could not encode camera frame")
            return

        jpeg = encoded.tobytes()

        with self._frame_condition:
            self._latest_frame_jpeg = jpeg
            self._frame_sequence += 1
            self._frame_condition.notify_all()

    def wait_for_frame(self, last_sequence, timeout=10.0):
        """Wait for a newer JPEG frame without polling."""
        with self._frame_condition:
            self._frame_condition.wait_for(
                lambda: (
                    (
                        self._latest_frame_jpeg is not None
                        and self._frame_sequence > last_sequence
                    )
                    or self._state in ("stopping", "stopped", "error")
                ),
                timeout=timeout,
            )

            if self._frame_sequence <= last_sequence:
                return None, last_sequence, self._state

            return (
                self._latest_frame_jpeg,
                self._frame_sequence,
                self._state,
            )
