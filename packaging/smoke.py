"""Exercise the installed service, the three standard models and the species model."""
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
        assert all(health[f"{model}_ready"] for model in ("yolo", "keypoint", "flight", "species")), health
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

        # Species model: load the bundled BioCLIP 2 image tower and classify a crop end to end.
        import numpy as np

        from birdcull.species_id import SpeciesIdentifier

        guesses = SpeciesIdentifier().identify(np.full((180, 240, 3), 128, dtype=np.uint8))
        assert len(guesses) == 3 and 0.0 < guesses[0].prob <= 1.0, guesses
        # Windows NVIDIA edition: deep review must be offered and its server must start.
        # (CI has no GPU, so this checks the binaries load, not CUDA itself.)
        if os.environ.get("BIRDCULL_EXPECT_DEEP") == "llama":
            import subprocess

            from birdcull.config import LLAMA_SERVER_EXE

            assert health["deep_supported"] and health["deep_backend"] == "llama", health
            out = subprocess.run(
                [str(LLAMA_SERVER_EXE), "--version"], capture_output=True, text=True, timeout=120
            )
            print("llama-server --version:", (out.stdout + out.stderr).strip()[-400:])
            assert out.returncode == 0, out.returncode
        else:
            assert health["deep_backend"] in (None, "mlx"), health
        print(f"BirdCull {__version__} smoke test passed ({os.name})")


if __name__ == "__main__":
    main()
