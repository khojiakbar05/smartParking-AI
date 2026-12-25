from fastapi.testclient import TestClient

from api.main import create_app


class FiniteFrameService:
    """Supply a short frame sequence without starting camera inference."""

    def __init__(self):
        self.frames = (b"jpeg-frame-one", b"jpeg-frame-two")

    def start(self):
        pass

    def stop(self):
        pass

    def wait_for_frame(self, last_sequence, timeout=10.0):
        if last_sequence < len(self.frames):
            sequence = last_sequence + 1
            return self.frames[last_sequence], sequence, "running"
        return None, last_sequence, "error"


def test_mjpeg_stream_sends_new_frames_and_no_cache_headers():
    app = create_app(pipeline_service=FiniteFrameService())

    with (
        TestClient(app) as client,
        client.stream("GET", "/api/camera/stream") as response,
    ):
        body = b"".join(response.iter_bytes())
        content_type = response.headers["content-type"]
        cache_control = response.headers["cache-control"]

    assert response.status_code == 200
    assert content_type.startswith("multipart/x-mixed-replace; boundary=frame")
    assert cache_control == "no-cache, no-store, must-revalidate"
    assert response.headers["pragma"] == "no-cache"
    assert response.headers["expires"] == "0"
    assert response.headers["x-accel-buffering"] == "no"
    assert body.count(b"--frame\r\n") == 2
    assert body.count(b"Content-Type: image/jpeg\r\n") == 2
    assert b"Content-Length: 14\r\n\r\njpeg-frame-one\r\n" in body
    assert b"Content-Length: 14\r\n\r\njpeg-frame-two\r\n" in body
