# Models

Place a trained YOLOv8 weights file here as `solar_defects.pt` to enable the
deep-learning detector backend:

```
models/solar_defects.pt
```

When this file is present **and** `ultralytics` is installed, the pipeline uses
YOLOv8 automatically (`backend: auto`). When it is absent, the pipeline falls
back to the classical OpenCV detector so the project still runs end-to-end.

## Training your own model

```bash
pip install ultralytics
yolo detect train data=el_defects.yaml model=yolov8n.pt epochs=100 imgsz=640
cp runs/detect/train/weights/best.pt models/solar_defects.pt
```

A typical `el_defects.yaml` defines four classes:
`crack`, `micro_crack`, `dark_region`, `finger_interruption`.

> Model weights are intentionally git-ignored (see `.gitignore`) — distribute
> them via releases or an artifact store rather than committing large binaries.
