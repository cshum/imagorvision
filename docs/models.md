# ONNX models guide

`imagorvision` runs ONNX Runtime on CPU and supports embedded face detection plus external object detection models.

## Embedded YuNet face detector

Face detection is enabled by default and uses the embedded 227 KB `models/face_detection_yunet_2023mar.onnx` model, so no external download is needed. To disable face detection, pass `-vision-disable-face-detector` or set `VISION_DISABLE_FACE_DETECTOR=1`.

To load a different YuNet export, pass `-vision-face-model /path/to/yunet.onnx`. If you disable face detection, `imagorvision` ignores `-vision-face-model`. Adjust sensitivity with `-vision-face-score-threshold` (default `0.6`) and `-vision-face-iou-threshold` (default `0.3`).

## Supported object detection architectures

Pass `-vision-object-model /path/to/model.onnx` to enable object detection. With the default `-vision-object-type auto`, `imagorvision` inspects the model's input and output tensors at startup and selects the matching preprocessor and decoder.

| Architecture | `-vision-object-type` | Expected inputs | Expected outputs | Default score threshold |
|---|---|---|---|---|
| YOLOX (Megvii) | `yolox` | `[1, 3, H, W]` BGR `[0, 255]`, top-left 114 pad | `[1, N, 5+C]` grid-encoded | `0.25` |
| YOLOv8, YOLOv9, YOLO11, YOLO12 | `yolov8`, `yolov9`, `yolo11`, `yolo12` | `[1, 3, H, W]` RGB `[0, 1]`, centered 114 pad | `[1, 4+C, N]` or `[1, N, 4+C]` | `0.25` |
| YOLOv5 | `yolov5` | `[1, 3, H, W]` RGB `[0, 1]`, centered 114 pad | `[1, N, 5+C]` | `0.25` |
| YOLOv10 (NMS-free) | `yolov10` | `[1, 3, H, W]` RGB `[0, 1]`, centered 114 pad | `[1, N, 6]` (`x1, y1, x2, y2, score, class_id`) | `0.25` |
| RT-DETR and D-FINE (PyTorch export) | `rtdetr`, `dfine` | `images` `[1, 3, H, W]` RGB `[0, 1]` and optional `orig_target_sizes` `[1, 2]` int64 `[width, height]` | `labels`, `boxes`, `scores` | `0.5` |
| RT-DETR and D-FINE (Hugging Face export) | `rtdetr`, `dfine` | `pixel_values` `[1, 3, H, W]` RGB `[0, 1]` | `logits`, `pred_boxes` | `0.5` |

### Dynamic-shape YOLOX exports

Static YOLOX exports (such as `[1, 3549, 85]` at `416x416` or `[1, 8400, 85]` at `640x640`) auto-detect without extra flags. If your YOLOX export uses a dynamic output proposal dimension (such as `[1, -1, 85]` or `[1, -1, -1]`), pass `-vision-object-type yolox` so `imagorvision` runs YOLOX BGR preprocessing before inference.

## Custom labels and class filtering

By default, class IDs map to the 80 COCO labels (`person`, `bicycle`, `car`, through `toothbrush`). Pass `-vision-disable-face-detector` or set `VISION_DISABLE_FACE_DETECTOR=1` when you want object-only detections.

To use custom classes (such as a license plate, logo, or product model), pass a plain text file with one class name per line:

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  shumc/imagorvision \
  -imagor-unsafe \
  -vision-disable-face-detector \
  -vision-object-model /models/custom.onnx \
  -vision-object-labels /models/labels.txt
```

To keep only specific classes from a multi-class model, pass a comma-separated allowlist:

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  shumc/imagorvision \
  -imagor-unsafe \
  -vision-disable-face-detector \
  -vision-object-model /models/yolo11n.onnx \
  -vision-object-classes person,dog,cat
```

## Probe size, caching, and threading

- **Probe size.** `imagor` downscales source images to `-vips-detector-probe-size` (default `400`) before calling detectors. Raise `-vips-detector-probe-size 640` when running `640x640` object detectors so small objects are not lost before inference.
- **Caching.** Set `-vision-cache-size 500` (and optionally `-vision-cache-ttl 1h`) when the same source image paths are requested at multiple crop sizes. `draw_detections()`, `redact()`, and `redact_oval()` bypass the cache.
- **Threading.** `-vision-threads` defaults to `1` per session so concurrent imagor requests do not oversubscribe CPU cores. Increase it only if request concurrency is low and you want lower single-request latency.
