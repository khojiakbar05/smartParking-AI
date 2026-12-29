
"""Thread-safe bridge between the camera pipeline and API clients."""

import copy
import logging
import threading
from datetime import UTC, datetime
from queue import Empty, Full, Queue
from typing import Any

import cv2

from parking_detection import (
    configured_slot_classifier_path,
    run as run_parking_pipeline,
)

logger = logging.getLogger(__name__)


class ParkingPipelineService:
    """Manage one background parking pipeline and publish observations."""

    SUBSCRIBER_QUEUE_SIZE = 1
    JPEG_QUALITY = 80
    SHUTDOWN_TIMEOUT = 15.0
    TERMINAL_STATES = frozenset({"stopping", "stopped", "error"})

    def __init__(
        self,
        runner=None,
        slot_classifier_path=None,
    ):
        self._runner = (
            runner if runner is not None else run_parking_pipeline
        )

        self._slot_classifier_path = configured_slot_classifier_path(
            slot_classifier_path
        )

        self._lock = threading.RLock()
        self._frame_condition = threading.Condition(self._lock)

        # Camera frame management
        self._latest_frame_jpeg = None
        self._frame_sequence = 0

        # Pipeline lifecycle
        self._stop_event = threading.Event()
        self._thread = None

        # WebSocket subscribers
        self._subscribers = set()

        # Parking observations
        self._snapshot = None
        self._last_signature = None

        # Runtime status
        self._state = "stopped"
        self._camera_status = "disconnected"
        self._error = None
        self._state_changed_at = None

    @staticmethod
    def _now():
        """Return a timezone-aware UTC timestamp."""
        return datetime.now(UTC).isoformat(
            timespec="milliseconds"
        )

    # ---------------------------------------------------------
    # Pipeline lifecycle
    # ---------------------------------------------------------

    def start(self):
        """Start the background pipeline if it is not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                logger.debug("Parking pipeline is already active")
                return

            self._stop_event = threading.Event()

            self._state = "starting"
            self._camera_status = "starting"
            self._error = None
            self._state_changed_at = self._now()

            # Remove stale observations from previous runs.
            self._snapshot = None
            self._last_signature = None
            self._latest_frame_jpeg = None

            self._frame_condition.notify_all()

            self._thread = threading.Thread(
                target=self._run,
                name="smartparking-api-pipeline",
                daemon=True,
            )

            self._thread.start()

            logger.info("Parking pipeline startup requested")

    def _run(self):
        """Execute the parking pipeline inside its worker thread."""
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
                logger.info("Parking pipeline stopped")
                return

            with self._lock:
                if self._state == "error":
                    return

            self._set_state(
                "error",
                (
                    "Parking pipeline stopped unexpectedly. "
                    f"Exit code: {result}"
                ),
            )

        except Exception as exc:
            logger.exception("Parking pipeline worker failed")

            self._set_state(
                "error",
                f"{type(exc).__name__}: {exc}",
            )

    def stop(self, timeout=SHUTDOWN_TIMEOUT):
        """Request pipeline shutdown and wait for worker termination."""
        with self._lock:
            thread = self._thread

            if thread is None:
                self._state = "stopped"
                self._camera_status = "disconnected"
                self._error = None
                self._state_changed_at = self._now()
                self._frame_condition.notify_all()
                return

            if not thread.is_alive():
                if self._state != "error":
                    self._state = "stopped"
                    self._camera_status = "disconnected"
                    self._error = None

                self._state_changed_at = self._now()
                self._frame_condition.notify_all()
                return

            self._state = "stopping"
            self._state_changed_at = self._now()

            self._stop_event.set()
            self._frame_condition.notify_all()

        logger.info("Waiting for parking pipeline shutdown")

        thread.join(timeout=max(0.0, timeout))

        with self._lock:
            if thread.is_alive():
                self._state = "error"
                self._error = (
                    "Pipeline shutdown timed out; "
                    "camera release is pending."
                )

                logger.error(self._error)

            elif self._state != "error":
                self._state = "stopped"
                self._camera_status = "disconnected"
                self._error = None

                logger.info("Parking pipeline stopped successfully")

            self._state_changed_at = self._now()
            self._frame_condition.notify_all()

    # ---------------------------------------------------------
    # Parking snapshot management
    # ---------------------------------------------------------

    @staticmethod
    def _signature(snapshot):
        """Generate a signature ignoring timestamps and minor jitter."""
        summary = tuple(
            sorted(snapshot["summary"].items())
        )

        slots = tuple(
            sorted(
                (
                    slot["slot_id"],
                    slot["status"],
                    (
                        None
                        if slot["confidence"] is None
                        else round(slot["confidence"], 2)
                    ),
                )
                for slot in snapshot["slots"]
            )
        )

        return (
            summary,
            slots,
            snapshot.get("status_source"),
        )

    def publish(self, snapshot):
        """Store a snapshot and broadcast meaningful changes."""
        signature = self._signature(snapshot)

        with self._lock:
            self._snapshot = copy.deepcopy(snapshot)

            if signature == self._last_signature:
                return

            self._last_signature = signature

            event = copy.deepcopy(snapshot)
            event["type"] = "parking_status"

            self._broadcast(event)

    def snapshot(self):
        """Return an independent copy of the latest parking snapshot."""
        with self._lock:
            return copy.deepcopy(self._snapshot)

    # ---------------------------------------------------------
    # Subscriber management
    # ---------------------------------------------------------

    def _enqueue_latest(self, subscriber, event):
        """Replace an outdated queued event with the latest event."""
        if subscriber.full():
            try:
                subscriber.get_nowait()
            except Empty:
                pass

        try:
            subscriber.put_nowait(copy.deepcopy(event))
        except Full:
            logger.debug("Subscriber queue is full")

    def _broadcast(self, event):
        """Broadcast an independent event to each subscriber."""
        for subscriber in tuple(self._subscribers):
            self._enqueue_latest(subscriber, event)

    def subscribe(self):
        """Register a subscriber and return the current pipeline state."""
        subscriber = Queue(
            maxsize=self.SUBSCRIBER_QUEUE_SIZE
        )

        with self._lock:
            self._subscribers.add(subscriber)

            return (
                subscriber,
                copy.deepcopy(self._snapshot),
                self._state,
                self._error,
            )

    def unsubscribe(self, subscriber):
        """Remove a subscriber safely."""
        with self._lock:
            self._subscribers.discard(subscriber)

    # ---------------------------------------------------------
    # Pipeline and camera status
    # ---------------------------------------------------------

    def _set_state(self, state, error=None):
        """Update pipeline state and notify subscribers of failures."""
        with self._lock:
            previous_state = self._state

            self._state = state
            self._error = error
            self._state_changed_at = self._now()

            if previous_state != state:
                self._frame_condition.notify_all()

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

                self._broadcast(event)

    def _set_camera_status(self, camera_status):
        """Update camera connection status."""
        with self._lock:
            if self._camera_status == camera_status:
                return

            previous_status = self._camera_status
            self._camera_status = camera_status

            logger.info(
                "Parking camera status: %s -> %s",
                previous_status,
                camera_status,
            )

    def status(self):
        """Return the current pipeline and camera health information."""
        with self._lock:
            return {
                "pipeline_status": self._state,
                "camera_status": self._camera_status,
                "ready": (
                    self._snapshot is not None
                    and self._state == "running"
                ),
                "frame_ready": (
                    self._latest_frame_jpeg is not None
                ),
                "last_update": (
                    self._snapshot or {}
                ).get("timestamp"),
                "state_changed_at": self._state_changed_at,
                "error": self._error,
            }

    # ---------------------------------------------------------
    # Camera frame management
    # ---------------------------------------------------------

    def publish_frame(self, frame):
        """Encode and publish the latest annotated camera frame."""
        try:
            success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    self.JPEG_QUALITY,
                ],
            )

            if not success:
                logger.warning("Could not encode camera frame")
                return

            jpeg = encoded.tobytes()

        except Exception:
            logger.exception("Camera frame encoding failed")
            return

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
                    or self._state in self.TERMINAL_STATES
                ),
                timeout=max(0.0, timeout),
            )

            if self._frame_sequence <= last_sequence:
                return None, last_sequence, self._state

            return (
                self._latest_frame_jpeg,
                self._frame_sequence,
                self._state,
            )
