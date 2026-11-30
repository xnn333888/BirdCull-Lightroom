"""Exercise the installed service and all three downloaded standard models."""
import os
import tempfile
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from birdcull import __version__
from birdcull.server import app


def main() -> None:
    with tempfile.TemporaryDirectory() as directory, TestClient(app) as client:
        photo = Path(directory) / "鸟类测试.jpg"
        Image.new("RGB", (640, 480), (120, 160, 200)).save(photo)
        health = client.get("/health").json()
        assert health["version"] == __version__, health
        assert all(health[f"{model}_ready"] for model in ("yolo", "keypoint", "flight")), health
        for route in ("/", "/monitor"):
            assert client.get(route).is_success, route
        assert client.get("/thumb", params={"path": str(photo)}).headers["content-type"] == "image/jpeg"

        job = client.post("/scan-folder", json={"folder": directory}).json()
        for _ in range(180):
            result = client.get(f"/jobs/{job['job_id']}").json()
            if result["status"] not in ("queued", "running"):
                break
            time.sleep(1)
        assert result["status"] == "done", result
        assert len(result["results"]) == 1, result
        assert result["results"][0]["error"] is None, result

        # A blank image does not use the auxiliary models. Load them explicitly.
        from birdcull.stage1_detector import Stage1Detector

        detector = Stage1Detector()
        detector._load_keypoint_model()
        detector._load_flight_model()
        assert detector._kp_model is not None
        assert detector._flight_model is not None
        print(f"BirdCull {__version__} smoke test passed ({os.name})")


if __name__ == "__main__":
    main()
