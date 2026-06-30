# Solar Cell Defect Detection with MES Integration

A computer-vision pipeline for finding defects in solar cell EL
(electroluminescence) images and reporting the results to a manufacturing
execution system (MES). It covers the full path an inline inspection station
would use: preprocess the image, detect defects, score severity, push the result
to MES over TCP, and archive the image for traceability.

The repo runs without any external setup. It ships a synthetic EL image
generator, a classical OpenCV detector, and a small mock MES server, so you can
clone it and watch the whole pipeline work end to end. If you have a trained
YOLOv8 model and a real MES/SMB endpoint, it uses those instead.

[![CI](https://github.com/sdshan99/solar-cell-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/sdshan99/solar-cell-defect-detection/actions)

## Background

I've been working with computer vision for manufacturing since 2025, mostly
around defect inspection, image preprocessing, and feeding model output back
into production systems. This project pulls that together into a working
end-to-end system for solar cell EL inspection.

## What it does

- Preprocessing: denoise, normalize, CLAHE contrast enhancement
- Detection: YOLOv8 when a model is available, otherwise a classical OpenCV
  detector (adaptive threshold, morphology, contour shape analysis)
- Defect classes: `crack`, `micro_crack`, `dark_region`, `finger_interruption`
- Severity: `OK` / `MINOR` / `CRITICAL`, with thresholds set in config
- MES reporting: newline-delimited JSON over TCP, fails gracefully if MES is down
- Archiving: SMB/CIFS upload via PySMB, with a local-folder fallback
- Output: a traceability JSON and an annotated PNG for every cell

## Example output

Each inspected cell gets an annotated overlay with defect boxes and a severity
banner:

| OK (pass) | MINOR (pass) | CRITICAL (fail) |
|:---:|:---:|:---:|
| ![OK cell](docs/examples/ok_cell.png) | ![Minor defects](docs/examples/minor_defects.png) | ![Critical cracks](docs/examples/critical_cracks.png) |
| no defects | dark region + micro-crack | full-length cracks |

The busbar and finger conductor grid is left alone; only genuine dark anomalies
(cracks, dead regions) get flagged.

## Architecture

```
        ┌──────────────────────────┐
        │   EL Image (test line)   │
        └─────────────┬────────────┘
                      ▼
        ┌──────────────────────────┐
        │   Preprocessing          │  denoise, normalize, CLAHE
        └─────────────┬────────────┘
                      ▼
        ┌──────────────────────────┐
        │  Detector (YOLOv8 / CV)  │  bounding boxes + labels
        └─────────────┬────────────┘
                      ▼
        ┌──────────────────────────┐
        │   Severity Classifier    │  OK / MINOR / CRITICAL
        └─────────────┬────────────┘
                      ▼
        ┌──────────────────────────┐
        │   MES JSON Generator     │  traceability payload
        └─────────────┬────────────┘
        ┌─────────────┼────────────┐
        ▼             ▼            ▼
 ┌────────────┐ ┌───────────┐ ┌──────────────┐
 │ TCP/IP MES │ │ SMB Store │ │ Local JSON + │
 │   send     │ │  archive  │ │ annotated PNG│
 └────────────┘ └───────────┘ └──────────────┘
```

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate synthetic EL images and inspect them (no model or server needed)
python -m src.main --generate 8

# Or inspect a folder / a single image
python -m src.main --input samples/el_images
python -m src.main --input path/to/cell.png
```

Results are written to `output/`:

- `output/<cell_id>.json` is the MES traceability payload
- `output/<cell_id>_annotated.png` is the image with defect boxes and a banner

A run prints a short summary:

```
=== Inspection summary ===
Cells inspected : 8
  OK       : 3
  MINOR    : 3
  CRITICAL : 2
Yield (pass)    : 75.0%
Results written : output/
```

### Running against a live MES server

```bash
# Terminal 1: start the mock MES server
python tools/mock_mes_server.py

# Terminal 2: stream inspection results to it
python -m src.main --generate 8 --mes
```

### Using the YOLOv8 backend

```bash
pip install ultralytics
# put trained weights at models/solar_defects.pt (see models/README.md)
python -m src.main --input samples/el_images --backend yolo
```

## Code layout

| File | What it does |
|---|---|
| `src/preprocess.py` | EL image cleanup (denoise, normalize, CLAHE) |
| `src/detect.py` | `DefectDetector`: YOLOv8 backend plus classical CV fallback |
| `src/classify.py` | Severity scoring with configurable thresholds |
| `src/mes.py` | MES payload builder and TCP client |
| `src/smb_store.py` | SMB archiver with local fallback |
| `src/pipeline.py` | Ties the per-cell workflow together, writes the overlay |
| `src/synthetic.py` | Reproducible synthetic EL image generator |
| `src/config.py` | YAML and dataclass configuration |
| `src/main.py` | Command-line entry point |
| `tools/mock_mes_server.py` | Mock MES TCP server for local runs |
| `tests/` | Unit and end-to-end tests (pytest) |

Sample traceability payload:

```json
{
  "schema": "solarcell.el.inspection/1.0",
  "cell_id": "CELL_00042_def",
  "line_id": "LINE-01",
  "station": "EL-INSPECT-01",
  "model_version": "solar_defects.pt",
  "severity": "CRITICAL",
  "result": "FAIL",
  "defect_count": 2,
  "defects": [
    {"label": "crack", "confidence": 0.91,
     "bbox": {"x": 120, "y": 64, "w": 210, "h": 18}, "area_px": 980}
  ],
  "timestamp": "2026-06-30T09:02:00+00:00",
  "backend": "classical"
}
```

## Configuration

Everything is driven by `config.yaml`, and CLI flags override the file. The main
settings:

- `detector.backend`: `auto`, `yolo`, or `classical`
- `severity.critical_count` and `severity.critical_labels`
- `mes.enabled`, `mes.host`, `mes.port`
- `smb.enabled` and credentials, plus `smb.local_fallback_dir`

## Testing

```bash
pytest -q
```

The tests cover preprocessing output shapes, the severity logic, the MES payload
and transport (including the case where MES is unreachable), and a full pipeline
run on generated images. CI runs them on Python 3.10 to 3.12.

## Docker

```bash
docker build -t solar-el-inspect .
docker run --rm -v "$PWD/output:/app/output" solar-el-inspect --generate 8
```

## Project structure

```
solar-cell-defect-detection/
├── README.md
├── config.yaml
├── requirements.txt
├── Dockerfile
├── LICENSE
├── models/                 # put solar_defects.pt here (git-ignored)
├── src/
│   ├── preprocess.py
│   ├── detect.py
│   ├── classify.py
│   ├── mes.py
│   ├── smb_store.py
│   ├── synthetic.py
│   ├── config.py
│   ├── pipeline.py
│   └── main.py
├── tools/
│   └── mock_mes_server.py
├── tests/
│   ├── test_preprocess.py
│   ├── test_classify.py
│   ├── test_mes.py
│   └── test_pipeline.py
└── .github/workflows/ci.yml
```

## Built with

Python, OpenCV, NumPy, YOLOv8 (Ultralytics, optional), PySMB (optional), TCP
sockets, pytest, Docker, GitHub Actions.

## How it fits a production line

1. The EL tester captures a cell or module image.
2. The pipeline preprocesses it and detects cracks and dark regions.
3. Severity decides pass or fail.
4. MES gets the result over TCP.
5. The image is archived on SMB for traceability.
6. Operators review the annotated overlays.

## Possible next steps

- Correlate with IV-curve data and AOI results
- Module-level (multi-cell) EL stitching
- A REST endpoint for MES alongside the TCP channel
- A yield dashboard (Grafana/Prometheus)
- Retraining loop to feed field misses back into YOLOv8

## License

MIT, see [LICENSE](LICENSE).
