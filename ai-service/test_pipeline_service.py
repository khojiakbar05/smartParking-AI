import threading

import time

import cv2
import cv2
import numpy as np

from api.service import ParkingPipelineService


def test_pipeline_starts_and_stops_cleanly():
    started = threading.Event()

    def runner(stop_event, on_state, **kwargs):
        on_state("running")
        started.set()
        stop_event.wait(2)
        return 0

    service = ParkingPipelineService(runner=runner)

    service.start()
    assert started.wait(2)

    assert service.status()["pipeline_status"] == "running"

    service.stop(timeout=3)

    assert service.status()["pipeline_status"] == "stopped"
    assert service.status()["camera_status"] == "disconnected"


def test_unexpected_pipeline_exit_sets_error():
    def runner(**kwargs):
        return 0

    service = ParkingPipelineService(runner=runner)
    service.start()
    service._thread.join(timeout=2)

    status = service.status()

    assert status["pipeline_status"] == "error"
    assert "stopped unexpectedly" in status["error"]


def test_pipeline_exception_sets_error():
    def runner(**kwargs):
        raise RuntimeError("Camera initialization failed")

    service = ParkingPipelineService(runner=runner)
    service.start()
    service._thread.join(timeout=2)

    status = service.status()

    assert status["pipeline_status"] == "error"
    assert "Camera initialization failed" in status["error"]


def test_stop_timeout_preserves_error_state():
    started = threading.Event()
    release = threading.Event()

    def runner(**kwargs):
        started.set()
        release.wait(2)
        return 0

    service = ParkingPipelineService(runner=runner)
    service.start()

    assert started.wait(2)

    service.stop(timeout=0.01)

    assert service.status()["pipeline_status"] == "error"
    assert "timed out" in service.status()["error"]

    release.set()
    service._thread.join(timeout=2)

    assert not service._thread.is_alive()
    assert service.status()["pipeline_status"] == "error"


def test_subscribers_receive_latest_snapshot_without_blocking():
    service = ParkingPipelineService()

    subscriber_a, _, _, _ = service.subscribe()
    subscriber_b, _, _, _ = service.subscribe()

    first = {
        "timestamp": "2026-12-20T10:00:00Z",
        "summary": {
            "VACANT": 1,
            "OCCUPIED": 0,
            "UNKNOWN": 0,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.95,
            }
        ],
        "status_source": "classifier",
    }

    service.publish(first)

    event_a = subscriber_a.get_nowait()
    event_b = subscriber_b.get_nowait()

    assert event_a["type"] == "parking_status"
    assert event_b["type"] == "parking_status"
    assert event_a["slots"][0]["status"] == "VACANT"

    # The queue keeps only the latest observation.
    second = {
        **first,
        "timestamp": "2026-12-20T10:00:01Z",
        "summary": {
            "VACANT": 0,
            "OCCUPIED": 1,
            "UNKNOWN": 0,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "OCCUPIED",
                "confidence": 0.98,
            }
        ],
    }

    service.publish(second)

    assert subscriber_a.get_nowait()["slots"][0]["status"] == "OCCUPIED"
    assert subscriber_b.get_nowait()["slots"][0]["status"] == "OCCUPIED"


def test_duplicate_snapshot_is_not_published_twice():
    service = ParkingPipelineService()
    subscriber, _, _, _ = service.subscribe()

    snapshot = {
        "timestamp": "2026-12-20T10:00:00Z",
        "summary": {
            "VACANT": 1,
            "OCCUPIED": 0,
            "UNKNOWN": 0,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.95,
            }
        ],
        "status_source": "classifier",
    }

    service.publish(snapshot)
    first_event = subscriber.get_nowait()

    duplicate = {
        **snapshot,
        "timestamp": "2026-12-20T10:00:01Z",
    }

    service.publish(duplicate)

    assert subscriber.empty()
    assert service.snapshot()["timestamp"] == duplicate["timestamp"]
    assert first_event["timestamp"] == snapshot["timestamp"]


def test_unsubscribe_removes_subscriber():
    service = ParkingPipelineService()

    subscriber, _, _, _ = service.subscribe()

    assert subscriber in service._subscribers

    service.unsubscribe(subscriber)

    assert subscriber not in service._subscribers


def test_stop_without_thread():
    service = ParkingPipelineService()

    service.stop()

    status = service.status()

    assert status["pipeline_status"] == "stopped"
    assert status["camera_status"] == "disconnected"


def test_start_does_not_create_duplicate_threads():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def runner(stop_event, **kwargs):
        calls.append(1)
        started.set()
        release.wait(2)
        return 0

    service = ParkingPipelineService(runner=runner)

    service.start()
    assert started.wait(2)

    original_thread = service._thread

    service.start()

    assert service._thread is original_thread
    assert len(calls) == 1

    release.set()
    original_thread.join(timeout=2)
    

def test_subscribe_returns_existing_snapshot():
    service = ParkingPipelineService()

    snapshot = {
        "timestamp": "2026-12-30T08:00:00Z",
        "summary": {
            "VACANT": 1,
            "OCCUPIED": 0,
            "UNKNOWN": 0,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.95,
            }
        ],
        "status_source": "classifier",
    }

    service.publish(snapshot)

    subscriber, initial, state, error = service.subscribe()

    assert initial == snapshot
    assert state == "stopped"
    assert error is None
    assert subscriber in service._subscribers    
    
    
def test_pipeline_error_notifies_subscribers():
    service = ParkingPipelineService()

    subscriber, _, _, _ = service.subscribe()

    service._set_state(
        "error",
        "Camera connection failed",
    )

    event = subscriber.get_nowait()

    assert event["type"] == "pipeline_status"
    assert event["success"] is False
    assert event["status"] == "error"
    assert event["error"] == "Camera connection failed"    
    
def test_camera_status_updates_correctly():
    service = ParkingPipelineService()

    service._set_camera_status("connected")

    assert service.status()["camera_status"] == "connected"

    service._set_camera_status("connected")

    assert service.status()["camera_status"] == "connected"

    service._set_camera_status("disconnected")

    assert service.status()["camera_status"] == "disconnected"


def test_publish_frame_updates_sequence():
    service = ParkingPipelineService()

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    service.publish_frame(frame)

    jpeg, sequence, state = service.wait_for_frame(
        last_sequence=0,
        timeout=1,
    )

    assert jpeg is not None
    assert jpeg.startswith(b"\xff\xd8")
    assert sequence == 1
    assert state == "stopped"    
    

def test_wait_for_frame_returns_none_on_timeout():
    service = ParkingPipelineService()

    service._state = "running"

    started_at = time.monotonic()

    frame, sequence, state = service.wait_for_frame(
        last_sequence=0,
        timeout=0.05,
    )

    elapsed = time.monotonic() - started_at

    assert frame is None
    assert sequence == 0
    assert state == "running"
    assert elapsed >= 0.04

    
def test_publish_frame_handles_encoding_failure(monkeypatch):
    service = ParkingPipelineService()

    def fail_encoding(*args, **kwargs):
        raise cv2.error("Encoding failed")

    monkeypatch.setattr(
        "api.service.cv2.imencode",
        fail_encoding,
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    service.publish_frame(frame)

    assert service.status()["frame_ready"] is False    
    
def test_publish_frame_handles_unsuccessful_encoding(monkeypatch):
    service = ParkingPipelineService()

    monkeypatch.setattr(
        "api.service.cv2.imencode",
        lambda *args, **kwargs: (False, None),
    )

    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    service.publish_frame(frame)

    assert service.status()["frame_ready"] is False    
    
    
def test_snapshot_returns_independent_copy():
    service = ParkingPipelineService()

    snapshot = {
        "timestamp": "2026-12-30T08:00:00Z",
        "summary": {
            "VACANT": 1,
            "OCCUPIED": 0,
            "UNKNOWN": 0,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.95,
            }
        ],
        "status_source": "classifier",
    }

    service.publish(snapshot)

    result = service.snapshot()
    result["slots"][0]["status"] = "OCCUPIED"

    assert service.snapshot()["slots"][0]["status"] == "VACANT"    
       
       
def test_slot_order_does_not_change_signature():
    first = {
        "summary": {
            "VACANT": 1,
            "OCCUPIED": 1,
        },
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.95,
            },
            {
                "slot_id": "P02",
                "status": "OCCUPIED",
                "confidence": 0.98,
            },
        ],
        "status_source": "classifier",
    }

    second = {
        **first,
        "slots": list(reversed(first["slots"])),
    }

    assert (
        ParkingPipelineService._signature(first)
        == ParkingPipelineService._signature(second)
    )
       
       
def test_confidence_jitter_does_not_change_signature():
    first = {
        "summary": {"VACANT": 1},
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.951,
            }
        ],
        "status_source": "classifier",
    }

    second = {
        "summary": {"VACANT": 1},
        "slots": [
            {
                "slot_id": "P01",
                "status": "VACANT",
                "confidence": 0.954,
            }
        ],
        "status_source": "classifier",
    }

    assert (
        ParkingPipelineService._signature(first)
        == ParkingPipelineService._signature(second)
    )       