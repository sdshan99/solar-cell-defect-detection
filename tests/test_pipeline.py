import json
import os

from src.config import AppConfig
from src.detect import DefectDetector
from src.pipeline import InspectionPipeline
from src.synthetic import generate_el_image, generate_dataset


def test_synthetic_generator_is_deterministic():
    a, la = generate_el_image(size=128, seed=7)
    b, lb = generate_el_image(size=128, seed=7)
    assert (a == b).all()
    assert la == lb


def test_classical_detector_finds_injected_defects():
    # Force a defective image, then confirm the classical backend finds it.
    img, labels = generate_el_image(size=256, seed=3, defect_prob=1.0, max_defects=4)
    from src.preprocess import preprocess

    det = DefectDetector(backend="classical")
    detections = det.detect(preprocess(img))
    assert len(detections) >= 1


def test_pipeline_end_to_end(tmp_path):
    sample_dir = tmp_path / "samples"
    paths = generate_dataset(str(sample_dir), count=4, seed=100)
    assert len(paths) == 4

    cfg = AppConfig()
    cfg.output_dir = str(tmp_path / "out")
    cfg.detector.backend = "classical"
    cfg.mes.enabled = False
    cfg.smb.enabled = False
    cfg.smb.local_fallback_dir = str(tmp_path / "archive")

    pipeline = InspectionPipeline(cfg)
    results = pipeline.inspect_path(str(sample_dir))

    assert len(results) == 4
    for r in results:
        assert r["severity"] in ("OK", "MINOR", "CRITICAL")
        # Traceability JSON exists and is valid.
        assert os.path.exists(r["traceability_json"])
        with open(r["traceability_json"]) as fh:
            data = json.load(fh)
        assert data["cell_id"] == r["cell_id"]
        # Annotated overlay and archive both produced.
        assert os.path.exists(r["annotated_image"])
        assert os.path.exists(r["archive_uri"])
