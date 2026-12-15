"""Unit & integration tests for BirdCull core modules."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from birdcull.burst_grouper import BurstItem, group_bursts
from birdcull.config import CullConfig, PhotoCullResult, Stage1Result, Stage2Result
from birdcull.image_io import compute_dhash, hamming_distance, load_photo
from birdcull.scorer import finalize_batch_rankings
from birdcull.stage1_detector import (
    classify_head_angle_fast,
    compute_background_cleanliness,
    compute_framing_score,
    compute_tenengrad_sharpness,
    iso_sharpness_factor,
    size_compensation,
)
from birdcull.stage2_vlm import parse_vlm_json
from birdcull.xmp_writer import NS, write_xmp_sidecar


def test_sharpness_blur_vs_sharp():
    # Sharp high-frequency checkerboard vs blurred version
    grid = np.zeros((320, 320, 3), dtype=np.uint8)
    grid[::8, :] = 255
    grid[:, ::8] = 255
    blurred = cv2.GaussianBlur(grid, (15, 15), 5.0)

    s_sharp = compute_tenengrad_sharpness(grid)
    s_blur = compute_tenengrad_sharpness(blurred)
    assert s_sharp > s_blur + 150.0


def test_fast_head_angle_and_background_cleanliness():
    assert classify_head_angle_fast(0.85, 0.72, 0.90, (0.4, 0.3), (0.6, 0.3), (0.5, 0.4)) == "正面直视"
    assert classify_head_angle_fast(0.95, 0.02, 0.85, (0.4, 0.3), (0.6, 0.3), (0.7, 0.4)) == "侧脸有眼神"
    assert classify_head_angle_fast(0.05, 0.08, 0.10, (0.4, 0.3), (0.6, 0.3), (0.5, 0.4)) == "背影或无眼"

    # Smooth sky background vs cluttered vertical reed background
    clean = np.full((400, 600, 3), (120, 160, 210), dtype=np.uint8)
    messy = clean.copy()
    messy[:, ::6, :] = 40
    bbox = (220, 140, 380, 260)
    bg_clean = compute_background_cleanliness(clean, bbox)
    bg_messy = compute_background_cleanliness(messy, bbox)
    assert bg_clean > bg_messy + 3.0
    assert compute_framing_score(600, 400, bbox, 0.08) > compute_framing_score(600, 400, (10, 10, 40, 30), 0.0025)


def test_iso_and_size_compensation():
    assert iso_sharpness_factor(400) == 1.0
    assert iso_sharpness_factor(800) == 1.0
    assert abs(iso_sharpness_factor(1600) - 0.95) < 1e-6
    assert abs(iso_sharpness_factor(3200) - 0.90) < 1e-6
    assert iso_sharpness_factor(1000000) == 0.5

    assert size_compensation(500.0, 350) == 500.0
    assert size_compensation(500.0, 100) < 500.0


def test_burst_grouping():
    items = [
        BurstItem(index=0, path="a.jpg", timestamp=1000.0, camera_key="Sony|A1", dhash=0b11110000),
        BurstItem(index=1, path="b.jpg", timestamp=1000.1, camera_key="Sony|A1", dhash=0b11110001),
        BurstItem(index=2, path="c.jpg", timestamp=1001.5, camera_key="Sony|A1", dhash=0b11110011),
        # Farther in time -> new burst
        BurstItem(index=3, path="d.jpg", timestamp=1020.0, camera_key="Sony|A1", dhash=0b11110000),
    ]
    groups = group_bursts(items, max_gap_seconds=3.0)
    assert groups[0][0] == groups[1][0] == groups[2][0]
    assert groups[0][1] == 3
    assert groups[3][0] != groups[0][0]
    assert groups[3][1] == 1


def test_vlm_json_parser():
    raw = """```json
    {
      "head_angle": "正面直视",
      "eye_contact": true,
      "eye_clarity": "极锐",
      "pose": "飞版展翅",
      "composition_score": 8.5,
      "background_score": 9.0,
      "aesthetic_score": 8.8,
      "summary": "正面飞版眼神极锐，背景虚化干净"
    }
    ```"""
    s2 = parse_vlm_json(raw)
    assert s2.evaluated is True
    assert s2.head_angle == "正面直视"
    assert s2.eye_contact is True
    assert s2.pose == "飞版展翅"
    assert s2.aesthetic_score == 8.8

    # Observation cross-check: 1 visible eye + beak pointing left overrides front-facing bias
    biased_raw = '{"beak_direction":"朝左","eyes_visible":1,"head_angle":"正面直视","eye_contact":true,"eye_clarity":"清晰","pose":"停栖","composition_score":7,"background_score":7,"aesthetic_score":7,"summary":"测试"}'
    s2_fixed = parse_vlm_json(biased_raw)
    assert s2_fixed.head_angle == "侧脸有眼神"


def test_scorer_burst_ranking_and_front_facing_boost():
    cfg = CullConfig(burst_top_k=1, prefer_front_facing=True)
    r_front = PhotoCullResult(
        path="/tmp/1.arw",
        filename="1.arw",
        burst_id="B001",
        burst_size=3,
        stage1=Stage1Result(
            bird_detected=True, bird_confidence=0.95, bird_area_ratio=0.08,
            head_sharpness=620.0, sharpness_tier="眼部极锐", passed_to_vlm=True,
        ),
        stage2=Stage2Result(
            evaluated=True, head_angle="正面直视", eye_contact=True, eye_clarity="极锐",
            pose="飞版展翅", composition_score=8.5, background_score=8.5, aesthetic_score=8.5,
            summary="正面飞版极锐",
        ),
    )
    r_back = PhotoCullResult(
        path="/tmp/2.arw",
        filename="2.arw",
        burst_id="B001",
        burst_size=3,
        stage1=Stage1Result(
            bird_detected=True, bird_confidence=0.92, bird_area_ratio=0.08,
            head_sharpness=610.0, sharpness_tier="眼部极锐", passed_to_vlm=True,
        ),
        stage2=Stage2Result(
            evaluated=True, head_angle="背影或无眼", eye_contact=False, eye_clarity="不可见",
            pose="停栖", composition_score=6.0, background_score=7.0, aesthetic_score=6.0,
            summary="背对镜头",
        ),
    )
    r_blur = PhotoCullResult(
        path="/tmp/3.arw",
        filename="3.arw",
        burst_id="B001",
        burst_size=3,
        stage1=Stage1Result(
            bird_detected=True, bird_confidence=0.80, bird_area_ratio=0.08,
            head_sharpness=120.0, sharpness_tier="模糊", passed_to_vlm=False,
        ),
    )

    ranked = finalize_batch_rankings([r_back, r_blur, r_front], cfg)
    by_name = {r.filename: r for r in ranked}
    assert by_name["1.arw"].burst_rank == 1
    assert by_name["1.arw"].pick_status == 1
    assert by_name["1.arw"].rating == 5
    assert "鸟类筛片>朝向>正面直视" in by_name["1.arw"].keywords
    assert "鸟类筛片>连拍>连拍精选" in by_name["1.arw"].keywords
    assert by_name["3.arw"].pick_status == -1
    assert by_name["1.arw"].overall_score > by_name["2.arw"].overall_score
    assert by_name["1.arw"].decision_reason.startswith("留用理由：")
    assert by_name["3.arw"].decision_reason.startswith("排除理由：")


def test_xmp_writer_preserves_existing_edits(tmp_path: Path):
    img_path = tmp_path / "DSC0001.JPG"
    Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(img_path)

    # Pre-existing XMP with a Lightroom Develop edit
    xmp_path = tmp_path / "DSC0001.xmp"
    xmp_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
        '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"'
        ' xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">'
        '<rdf:Description rdf:about="" crs:Exposure2012="+0.50" />'
        '</rdf:RDF></x:xmpmeta>',
        encoding="utf-8",
    )

    res = PhotoCullResult(
        path=str(img_path),
        filename=img_path.name,
        rating=5,
        pick_status=1,
        keywords=["鸟类筛片>朝向>正面直视", "鸟类筛片>姿态>飞版展翅"],
    )
    written = write_xmp_sidecar(res)
    assert written == xmp_path

    tree = ET.parse(xmp_path)
    desc = tree.getroot().find(f".//{{{NS['rdf']}}}Description")
    assert desc is not None
    assert desc.attrib.get("{http://ns.adobe.com/camera-raw-settings/1.0/}Exposure2012") == "+0.50"
    assert desc.attrib.get(f"{{{NS['xmp']}}}Rating") == "5"
    hier = [el.text for el in desc.findall(f".//{{{NS['lr']}}}hierarchicalSubject//{{{NS['rdf']}}}li")]
    assert "鸟类筛片|朝向|正面直视" in hier


def test_image_loader_and_dhash(tmp_path: Path):
    p = tmp_path / "sample.jpg"
    arr = np.random.default_rng(42).integers(0, 255, size=(400, 600, 3), dtype=np.uint8)
    Image.fromarray(arr).save(p)
    photo = load_photo(p)
    assert photo.width == 600 and photo.height == 400
    assert hamming_distance(photo.dhash, compute_dhash(photo.rgb)) == 0


def test_fastapi_health_and_job_lifecycle(tmp_path: Path):
    import time
    from fastapi.testclient import TestClient
    from birdcull.server import app

    img_path = tmp_path / "blank.jpg"
    Image.fromarray(np.full((256, 256, 3), 180, dtype=np.uint8)).save(img_path)

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ok"] is True

    create = client.post(
        "/jobs",
        json={"paths": [str(img_path)], "config": {"mode": "fast", "write_xmp": True}},
    )
    assert create.status_code == 200
    job_id = create.json()["job_id"]

    def wait_for_job(job_id: str) -> dict:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            result = client.get(f"/jobs/{job_id}").json()
            if result["status"] in ("done", "error", "cancelled"):
                return result
            time.sleep(0.2)
        raise AssertionError(f"Job did not finish: {job_id}")

    final = wait_for_job(job_id)
    assert final["status"] == "done"
    assert len(final["results"]) == 1
    assert final["results"][0]["stage1"]["bird_detected"] is False
    assert final["results"][0]["pick_status"] == -1
    assert (tmp_path / "blank.xmp").exists()

    # Verify local Web UI, thumbnail preview, and folder scan endpoints
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "BirdCull 鸟类智能筛片助手" in ui_resp.text

    thumb_resp = client.get("/thumb", params={"path": str(img_path)})
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"].startswith("image/jpeg")

    scan_resp = client.post("/scan-folder", json={"folder": str(tmp_path), "config": {"mode": "fast"}})
    assert scan_resp.status_code == 200
    assert scan_resp.json()["total"] == 1
    assert wait_for_job(scan_resp.json()["job_id"])["status"] == "done"

    mon_resp = client.get(f"/monitor/{job_id}")
    assert mon_resp.status_code == 200
    assert job_id in mon_resp.text
    assert "BirdCull 实时筛片监控" in mon_resp.text



def test_letterbox_mask_maps_back_without_padding_shift():
    from birdcull.stage1_detector import letterbox_mask_to_image

    # 1200x800 photo at imgsz=640 -> 640x427 content letterboxed into a 448x640 mask (~10px pad top/bottom)
    img_w, img_h = 1200, 800
    mask = np.zeros((448, 640), dtype=np.float32)
    gain = 640 / 1200
    pad_y = (448 - img_h * gain) / 2
    # Bird occupies rows 600..780 of the photo (near the bottom edge, where shifts are largest)
    y1, y2 = int(round(600 * gain + pad_y)), int(round(780 * gain + pad_y))
    mask[y1:y2, 100:200] = 1.0

    full = letterbox_mask_to_image(mask, img_w, img_h)
    assert full.shape == (img_h, img_w)
    rows = np.where(full.any(axis=1))[0]
    assert abs(int(rows[0]) - 600) <= 3
    assert abs(int(rows[-1]) - 779) <= 3

    # Masks that already match the photo size (retina_masks) pass through unchanged
    same = np.zeros((img_h, img_w), dtype=np.float32)
    same[10:20, 30:40] = 1.0
    assert np.array_equal(letterbox_mask_to_image(same, img_w, img_h) > 0, same > 0)


def test_vlm_cache_keeps_small_overview():
    from birdcull.pipeline import VLM_CACHE_LONG_SIDE, _shrink_for_vlm_cache

    big = np.zeros((1365, 2048, 3), dtype=np.uint8)
    small = _shrink_for_vlm_cache(big)
    assert max(small.shape[:2]) == VLM_CACHE_LONG_SIDE
    tiny = np.zeros((300, 400, 3), dtype=np.uint8)
    assert _shrink_for_vlm_cache(tiny) is tiny


def test_job_poll_tail_returns_recent_rows_and_full_counts(monkeypatch):
    import threading
    from fastapi.testclient import TestClient
    from birdcull import server

    release = threading.Event()

    def fake_run_batch(paths, config=None, progress_cb=None, cancel_check=None, item_cb=None):
        results = []
        for i, p in enumerate(paths):
            r = PhotoCullResult(path=p, filename=Path(p).name, pick_status=-1 if i % 2 else 0)
            item_cb(p, r)
            results.append(r)
        release.wait(5)
        return results

    monkeypatch.setattr(server._pipeline, "run_batch", fake_run_batch)
    client = TestClient(server.app)
    paths = [f"/photos/IMG_{i:04d}.JPG" for i in range(10)]
    job_id = client.post("/jobs", json={"paths": paths}).json()["job_id"]
    try:
        import time

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            d = client.get(f"/jobs/{job_id}", params={"tail": 3}).json()
            if d["partial_scanned"] == 10:
                break
            time.sleep(0.02)
        assert d["partial_scanned"] == 10
        assert d["partial_rejected"] == 5
        assert [r["filename"] for r in d["partial_results"]] == ["IMG_0007.JPG", "IMG_0008.JPG", "IMG_0009.JPG"]
        assert len(client.get(f"/jobs/{job_id}").json()["partial_results"]) == 10
    finally:
        release.set()


def test_size_compensation_never_zeroes_measurable_bird():
    # A 24px head used to lose ~220 points and read as sharpness 0
    assert size_compensation(200.0, 24) >= 200.0 * 0.6 - 1e-6
    assert size_compensation(800.0, 24) < 800.0


def test_primary_bird_prefers_sharp_subject_over_confident_blurry_bird():
    from birdcull.stage1_detector import COCO_BIRD_CLASS, COCO_KITE_CLASS, select_primary_bird

    rng = np.random.default_rng(0)
    rgb = np.full((800, 1200, 3), 150, dtype=np.uint8)
    # Sharp, detailed falcon (small, labelled "kite" by YOLO) on the left
    rgb[300:400, 100:220] = rng.integers(0, 255, size=(100, 120, 3), dtype=np.uint8)
    # Larger, out-of-focus magpie with higher confidence on the right
    blob = rng.integers(0, 255, size=(220, 260, 3), dtype=np.uint8)
    rgb[400:620, 800:1060] = cv2.GaussianBlur(blob, (0, 0), 8)

    boxes = np.array([[800, 400, 1060, 620], [100, 300, 220, 400]], dtype=np.float32)
    confs = np.array([0.82, 0.55], dtype=np.float32)
    classes = np.array([COCO_BIRD_CLASS, COCO_KITE_CLASS])
    assert select_primary_bird(rgb, boxes, confs, classes) == 1

    # With equally sharp birds, confidence and size still decide
    rgb2 = np.full((800, 1200, 3), 150, dtype=np.uint8)
    rgb2[300:400, 100:220] = rng.integers(0, 255, size=(100, 120, 3), dtype=np.uint8)
    rgb2[400:620, 800:1060] = rng.integers(0, 255, size=(220, 260, 3), dtype=np.uint8)
    assert select_primary_bird(rgb2, boxes, confs, classes) == 0


# ---------------------------------------------------------------------------
# Precise mode
# ---------------------------------------------------------------------------


class _Arr:
    """Minimal tensor stand-in exposing .cpu()/.float()/.numpy() like torch."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def cpu(self):
        return self

    def float(self):
        return _Arr(self.a.astype(np.float32))

    def numpy(self):
        return self.a

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return _Arr(self.a[i])


class _Boxes:
    def __init__(self, dets):
        self.xyxy = _Arr([d[0] for d in dets])
        self.conf = _Arr([d[1] for d in dets])
        self.cls = _Arr([d[2] for d in dets])

    def __len__(self):
        return len(self.xyxy)


class _Result:
    def __init__(self, dets, masks=None):
        self.boxes = _Boxes(dets) if dets else None
        self.masks = None if masks is None else type("M", (), {"data": _Arr(masks)})()


class _FakeYolo:
    """Returns detections per (imgsz, is_tile) so each detection path can be exercised."""

    def __init__(self, by_size=None, tile_dets=None):
        self.by_size = by_size or {}
        self.tile_dets = tile_dets or {}
        self.calls = []

    def predict(self, source, imgsz, **kw):
        if isinstance(source, list):
            self.calls.append(("tiles", imgsz))
            out = []
            for t_i, tile in enumerate(source):
                dets = self.tile_dets.get(t_i, [])
                th, tw = tile.shape[:2]
                masks = None
                if dets:
                    m = np.zeros((len(dets), th, tw), dtype=np.float32)
                    for k, (box, _c, _cls) in enumerate(dets):
                        x1, y1, x2, y2 = [int(v) for v in box]
                        m[k, y1:y2, x1:x2] = 1.0
                    masks = m
                out.append(_Result(dets, masks))
            return out
        self.calls.append(("full", imgsz))
        return [_Result(self.by_size.get(imgsz, []))]


def _scene():
    rng = np.random.default_rng(3)
    rgb = np.full((800, 1200, 3), 140, dtype=np.uint8)
    # Big soft magpie, small sharp falcon
    rgb[400:620, 800:1060] = cv2.GaussianBlur(rng.integers(0, 255, (220, 260, 3), dtype=np.uint8), (0, 0), 8)
    rgb[100:160, 150:230] = rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)
    return rgb


def _detector(fake):
    from birdcull.stage1_detector import Stage1Detector

    det = Stage1Detector()
    det._yolo = fake
    det._kp_checked = True  # no keypoint model -> segmentation/box sharpness path
    det._flight_checked = True
    return det


def _photo(rgb, full=None):
    from birdcull.image_io import PhotoData

    return PhotoData(path=Path("x.jpg"), rgb=rgb, width=rgb.shape[1], height=rgb.shape[0], full_rgb=full)


def test_precise_mode_runs_both_scales_and_finds_small_falcon():
    from birdcull.stage1_detector import COCO_BIRD_CLASS, COCO_KITE_CLASS

    magpie = ([800, 400, 1060, 620], 0.85, COCO_BIRD_CLASS)
    falcon = ([150, 100, 230, 160], 0.45, COCO_KITE_CLASS)
    fake = _FakeYolo(by_size={640: [magpie], 1280: [falcon, ([802, 401, 1058, 619], 0.80, COCO_BIRD_CLASS)]})
    rgb = _scene()

    std = _detector(fake).analyze(_photo(rgb)).result
    assert std.bbox == [800, 400, 1060, 620]  # standard: 640 found the magpie, no further search
    assert ("full", 1280) not in fake.calls

    fake.calls.clear()
    pre = _detector(fake).analyze(_photo(rgb), precise=True).result
    assert fake.calls == [("full", 640), ("full", 1280)]
    assert pre.bird_count == 2  # duplicate magpie from the 1280 pass merged away
    assert pre.bbox == [150, 100, 230, 160]  # sharp falcon chosen as subject


def test_precise_mode_tiles_when_both_scales_miss():
    from birdcull.stage1_detector import COCO_BIRD_CLASS, make_tiles

    rgb = _scene()
    tiles = make_tiles(1200, 800)
    assert len(tiles) == 4
    assert tiles[0][:2] == (0, 0) and tiles[-1][2:] == (1200, 800)
    # A bird found only in the top-left tile, in tile coordinates
    fake = _FakeYolo(tile_dets={0: [([150, 100, 230, 160], 0.3, COCO_BIRD_CLASS)]})
    res = _detector(fake).analyze(_photo(rgb), precise=True).result
    assert ("tiles", 1024) in fake.calls
    assert res.bird_detected and res.bbox == [150, 100, 230, 160]

    # Tile offset is applied for boxes in a lower-right tile
    x1, y1 = tiles[3][:2]
    fake2 = _FakeYolo(tile_dets={3: [([400 - x1, 450 - y1, 480 - x1, 520 - y1], 0.3, COCO_BIRD_CLASS)]})
    res2 = _detector(fake2).analyze(_photo(rgb), precise=True).result
    assert res2.bbox == [400, 450, 480, 520]


def test_detail_sharpness_uses_full_resolution():
    from birdcull.stage1_detector import COCO_BIRD_CLASS, measure_detail_sharpness

    rng = np.random.default_rng(5)
    full_sharp = rng.integers(0, 255, (1600, 2400, 3), dtype=np.uint8)
    # Slightly soft at full res; nearly indistinguishable once shrunk to the preview
    full_soft = cv2.GaussianBlur(full_sharp, (0, 0), 1.2)
    prev_sharp = cv2.resize(full_sharp, (1200, 800), interpolation=cv2.INTER_AREA)
    prev_soft = cv2.resize(full_soft, (1200, 800), interpolation=cv2.INTER_AREA)
    roi = (100, 100, 200, 200)
    d_sharp = measure_detail_sharpness(full_sharp, (800, 1200), roi)
    d_soft = measure_detail_sharpness(full_soft, (800, 1200), roi)
    assert d_soft < 0.6 * d_sharp
    p_sharp = measure_detail_sharpness(prev_sharp, (800, 1200), roi)
    p_soft = measure_detail_sharpness(prev_soft, (800, 1200), roi)
    assert (d_soft / d_sharp) < (p_soft / p_sharp)  # full-res separates them more clearly

    fake = _FakeYolo(by_size={640: [([100, 100, 200, 200], 0.9, COCO_BIRD_CLASS)]})
    res = _detector(fake).analyze(_photo(prev_sharp, full=full_sharp), precise=True).result
    assert res.detail_sharpness > 0
    res_std = _detector(fake).analyze(_photo(prev_sharp, full=full_sharp)).result
    assert res_std.detail_sharpness == 0.0


def test_flip_keypoint_fusion_swaps_eyes_and_keeps_confident_on_disagreement():
    from birdcull.stage1_detector import fuse_flip_keypoints

    coords = np.array([[0.30, 0.40], [0.60, 0.40], [0.20, 0.50]])
    vis = np.array([0.9, 0.1, 0.8])
    # Mirrored prediction of the same bird: eyes swapped and x mirrored
    coords_f = np.array([[0.41, 0.40], [0.71, 0.41], [0.80, 0.50]])
    vis_f = np.array([0.1, 0.8, 0.9])
    c, v = fuse_flip_keypoints(coords, vis, coords_f, vis_f)
    assert np.allclose(c[0], [0.295, 0.405], atol=1e-6)  # left eye averaged with un-mirrored right slot
    assert np.allclose(v, [0.85, 0.1, 0.85])
    # Strong disagreement: keep the more confident pass instead of averaging
    coords_f2 = coords_f.copy()
    coords_f2[1] = [0.2, 0.9]
    vis_mid = vis.copy()
    vis_mid[0] = 0.5  # flipped pass (0.8) is more confident -> its point wins
    c2, _ = fuse_flip_keypoints(coords, vis_mid, coords_f2, vis_f)
    assert np.allclose(c2[0], [0.8, 0.9])
    vis_low = vis.copy()
    vis_low[0] = 0.95
    c3, _ = fuse_flip_keypoints(coords, vis_low, coords_f2, vis_f)
    assert np.allclose(c3[0], coords[0])


def test_burst_ranking_uses_full_res_detail_in_precise_mode():
    def mk(name, detail):
        r = PhotoCullResult(path=f"/p/{name}", filename=name, burst_id="B001", burst_size=3)
        r.stage1 = Stage1Result(
            bird_detected=True, head_sharpness=450.0, sharpness_tier="主体清晰",
            head_angle_fast="侧脸有眼神", background_score=8.0, framing_score=8.0,
            bird_area_ratio=0.05, detail_sharpness=detail,
        )
        return r

    results = [mk("a.NEF", 40.0), mk("b.NEF", 100.0), mk("c.NEF", 70.0)]
    finalize_batch_rankings(results, CullConfig(mode="precise"))
    by = {r.filename: r for r in results}
    assert by["b.NEF"].burst_rank == 1 and by["b.NEF"].pick_status == 1
    assert by["a.NEF"].overall_score < by["c.NEF"].overall_score < by["b.NEF"].overall_score
    assert "原图眼部细节" in by["a.NEF"].decision_reason


def test_load_photo_keep_full(tmp_path: Path):
    p = tmp_path / "big.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (1500, 3000, 3), dtype=np.uint8)).save(p)
    ph = load_photo(p, max_long_side=1000, keep_full=True)
    assert max(ph.rgb.shape[:2]) == 1000
    assert ph.full_rgb is not None and ph.full_rgb.shape[:2] == (1500, 3000)
    assert load_photo(p, max_long_side=1000).full_rgb is None


# ---------------------------------------------------------------------------
# Species identification
# ---------------------------------------------------------------------------


def test_china_species_list_has_common_birds_and_mainland_names():
    from birdcull.species_id import load_species_table

    rows = load_species_table()
    zh = {r["zh"]: r for r in rows}
    assert 1200 <= len(rows) <= 1700
    for name in ("游隼", "灰喜鹊", "树麻雀", "环颈雉", "丹顶鹤", "白鹭", "震旦鸦雀", "黑脸琵鹭"):
        assert name in zh, name
    assert zh["游隼"]["latin"] == "Falco peregrinus"
    assert zh["树麻雀"]["zh_ioc"] == "麻雀"  # IOC name kept, mainland name shown
    assert "非洲鸵鸟" not in zh and "主红雀" not in zh


def test_species_text_embeddings_match_species_list():
    from birdcull.species_id import SPECIES_TEXT_EMB, load_species_table

    data = np.load(SPECIES_TEXT_EMB, allow_pickle=False)
    rows = load_species_table()
    assert [str(x) for x in data["latin"]] == [r["latin"] for r in rows]
    assert data["emb"].shape == (len(rows), 768)
    norms = np.linalg.norm(data["emb"].astype(np.float32), axis=1)
    assert np.allclose(norms, 1.0, atol=1e-2)
    assert 50.0 < float(data["logit_scale"]) <= 100.5


def test_prepare_crop_pads_to_square():
    from birdcull.species_id import IMAGE_MEAN, IMAGE_STD, prepare_crop

    wide = np.full((50, 200, 3), 255, dtype=np.uint8)  # flying bird: wide box
    x = prepare_crop(wide)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    white = (1.0 - IMAGE_MEAN) / IMAGE_STD
    assert np.allclose(x[:, 112, 112], white, atol=1e-3)  # bird kept whole in the middle
    assert not np.allclose(x[:, 2, 112], white, atol=1e-3)  # padded above, not stretched


def test_species_keyword_only_when_confident():
    from birdcull.scorer import build_keywords

    r = PhotoCullResult(path="/p/a.NEF", filename="a.NEF")
    r.stage1 = Stage1Result(bird_detected=True, sharpness_tier="主体清晰")
    r.species_zh, r.species_confidence = "游隼", 0.92
    assert "鸟类筛片>鸟种>游隼" in build_keywords(r)
    r.species_confidence = 0.3
    assert not any("鸟种" in k for k in build_keywords(r))


def test_pipeline_identifies_species_once_per_burst(tmp_path: Path):
    from birdcull.pipeline import BirdCullPipeline
    from birdcull.species_id import SpeciesGuess

    class FakeIdentifier:
        available = True
        loaded = False

        def __init__(self):
            self.calls = []

        def identify(self, crop, top_k=3):
            self.calls.append(crop.shape)
            return [SpeciesGuess("游隼", "Falco peregrinus", "Peregrine Falcon", 0.9),
                    SpeciesGuess("猎隼", "Falco cherrug", "Saker Falcon", 0.06)]

        def unload(self):
            pass

    results = []
    for i, (burst, rank, bird) in enumerate([("B001", 2, True), ("B001", 1, True), ("B001", 3, False), ("B002", 1, True)]):
        p = tmp_path / f"img{i}.jpg"
        Image.fromarray(np.full((300, 400, 3), 120, dtype=np.uint8)).save(p)
        r = PhotoCullResult(path=str(p), filename=p.name, burst_id=burst, burst_rank=rank)
        r.stage1 = Stage1Result(bird_detected=bird, sharpness_tier="主体清晰", bbox=[100, 100, 200, 160] if bird else None)
        results.append(r)

    pipe = BirdCullPipeline.__new__(BirdCullPipeline)
    pipe.species = FakeIdentifier()
    seen = []
    pipe._identify_species(results, None, None, lambda path, res: seen.append(path))

    assert len(pipe.species.calls) == 2  # one per burst, not one per photo
    assert seen == [results[1].path, results[3].path]  # best-ranked frame of each burst
    assert results[0].species_zh == "游隼" and results[0].species_candidates == ["游隼 90%", "猎隼 6%"]
    assert "鸟类筛片>鸟种>游隼" in results[0].keywords
    assert results[2].species_zh == ""  # no bird in that frame


# ---------------------------------------------------------------------------
# Deep review on Windows NVIDIA: llama.cpp llama-server backend
# ---------------------------------------------------------------------------

FAKE_LLAMA_SERVER = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
assert "--mmproj" in args and "-m" in args and args[args.index("-ngl") + 1] == "99"
ANSWER = {"beak_direction": "朝左", "eyes_visible": 1, "head_angle": "侧脸有眼神", "eye_contact": True,
          "eye_clarity": "极锐", "pose": "飞版展翅", "composition_score": 8.2,
          "background_score": 9.1, "aesthetic_score": 7.9, "summary": "展翅清晰，背景干净"}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        parts = req["messages"][0]["content"]
        images = [p for p in parts if p["type"] == "image_url"]
        ok = len(images) == 2 and all(p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in images)
        ok = ok and parts[-1]["type"] == "text" and req["temperature"] == 0.0
        text = "```json\n" + json.dumps(ANSWER, ensure_ascii=False) + "\n```" if ok else "bad request"
        self._send(200, {"choices": [{"message": {"content": text}}]})

HTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def _fake_llama_exe(tmp_path: Path) -> Path:
    import os
    import stat
    import sys

    script = tmp_path / "fake_llama.py"
    script.write_text(FAKE_LLAMA_SERVER, encoding="utf-8")
    exe = tmp_path / "llama-server"
    exe.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}' \"$@\"\n", encoding="utf-8")
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    assert os.access(exe, os.X_OK)
    return exe


def test_llama_server_evaluator_round_trip(tmp_path: Path):
    import sys

    import pytest

    if sys.platform == "win32":
        pytest.skip("uses a POSIX shell wrapper as the fake server")
    from birdcull.stage2_vlm import LlamaServerVLMEvaluator

    ev = LlamaServerVLMEvaluator(
        server_exe=_fake_llama_exe(tmp_path),
        model_paths=lambda: (tmp_path / "m.gguf", tmp_path / "mmproj.gguf"),
    )
    try:
        full = np.random.default_rng(0).integers(0, 255, (900, 1400, 3), dtype=np.uint8)
        res = ev.evaluate(full, full[100:300, 200:400])
        assert ev._model is not None  # server stays up between photos
        assert res.evaluated and res.pose == "飞版展翅" and res.eye_clarity == "极锐"
        assert res.background_score == 9.1 and res.summary == "展翅清晰，背景干净"
    finally:
        ev.unload()
    assert ev._model is None


def test_llama_server_evaluator_reports_crash(tmp_path: Path):
    import pytest

    from birdcull.stage2_vlm import LlamaServerVLMEvaluator

    bad = tmp_path / "llama-server"
    bad.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
    bad.chmod(0o755)
    ev = LlamaServerVLMEvaluator(server_exe=bad, model_paths=lambda: (bad, bad))
    with pytest.raises(RuntimeError, match="退出码 3"):
        ev.load()


def test_deep_backend_follows_bundled_llama_server(tmp_path: Path, monkeypatch):
    import sys

    from birdcull import config

    exe = tmp_path / "llama-server.exe"
    monkeypatch.setattr(config, "LLAMA_SERVER_EXE", exe)
    monkeypatch.setattr(config.sys, "platform", "win32")
    assert config.detect_deep_backend() is None  # standard Windows edition
    exe.write_bytes(b"MZ")
    assert config.detect_deep_backend() == "llama"  # NVIDIA edition
    monkeypatch.setattr(config.sys, "platform", sys.platform)


def test_pipeline_builds_deep_evaluator_for_this_backend(monkeypatch):
    from birdcull import pipeline as pl

    calls = {"load": 0, "evaluate": 0}

    class Broken:
        _model = None

        def load(self):
            calls["load"] += 1
            raise RuntimeError("无法下载或校验深度精评模型")

        def evaluate(self, *a):
            calls["evaluate"] += 1

    monkeypatch.setattr(pl, "make_vlm_evaluator", lambda model_id: Broken())
    p = pl.BirdCullPipeline.__new__(pl.BirdCullPipeline)
    p._vlm_evaluators = {}
    assert isinstance(p._get_vlm("x"), Broken)
