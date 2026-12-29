# ONNX models guide

`imagorvision` runs ONNX Runtime on CPU and supports embedded face detection plus external ONNX models for object detection, image embeddings, and image classification.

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

## Image embedding models

Pass `-vision-embed-model /path/to/model.onnx` to enable `filters:embed()` on `/meta` requests. The model must accept a single 4D NCHW float32 image input (`[1, 3, H, W]` or dynamic batch and spatial dimensions). Multi-input CLIP exports that bundle text and vision encoders in one file fail at startup. Export the vision encoder only.

`imagorvision` selects a 1D `[D]` or 2D `[1, D]` float32 output tensor at startup by checking `image_embeds`, `image_features`, `pooler_output`, `embedding`, and `embeddings` in order, then falling back to the first compatible 1D or 2D output. Set `-vision-embed-output` to pick a specific output tensor by name.

Vectors are L2-normalized to unit length by default. Pass `-vision-embed-disable-normalize` to return raw model outputs. `filters:embed()` accepts no URL arguments and returns HTTP `400` if arguments are provided.

### Preprocessing presets

Both `-vision-embed-preprocess` (default `clip`) and `-vision-classify-preprocess` (default `imagenet`) accept four presets:

| Preset | Resize mode | RGB mean | RGB std | Typical models |
|---|---|---|---|---|
| `imagenet` | Center crop | `0.485, 0.456, 0.406` | `0.229, 0.224, 0.225` | ResNet, MobileNet, ConvNeXt, ViT, DINOv2 |
| `clip` | Center crop | `0.48145466, 0.4578275, 0.40821073` | `0.26862954, 0.26130258, 0.27577711` | OpenAI CLIP, OpenCLIP |
| `siglip` | Stretch | `0.5, 0.5, 0.5` | `0.5, 0.5, 0.5` | SigLIP, SigLIP 2, BiT |
| `raw` | Stretch | `0, 0, 0` | `1, 1, 1` | Models that normalize internally |

## Image classification models

Pass `-vision-classify-model /path/to/model.onnx` to enable `filters:classify([top_k])` on `/meta` requests. Like embedding models, classifiers must accept a single 4D NCHW float32 image input and produce a 1D `[C]` or 2D `[1, C]` float32 output. At startup, `imagorvision` checks `logits`, `probabilities`, `probs`, `output`, and `output0` in order before falling back to the first compatible output. Set `-vision-classify-output` to pick a specific output tensor by name.

- **Labels.** Pass `-vision-classify-labels /path/to/labels.txt` with one class name per line. Without a labels file, class indices format as `class_0`, `class_1`, and so on.
- **Activation.** `-vision-classify-activation` defaults to `softmax` for single-label classifiers. Use `sigmoid` for multi-label models where classes are independent, or `none` when the ONNX graph already applies softmax or sigmoid.
- **Top-K and threshold.** `-vision-classify-top-k` sets the default prediction count (default `5`, max `1000`). A URL can override it per request with `filters:classify(3)`. Values outside `1..1000` return HTTP `400`. `-vision-classify-score-threshold` filters predictions below the threshold in `[0, 1]`.

## Probe size, caching, and threading

- **Probe size.** `imagor` downscales source images to `-vips-detector-probe-size` (default `400`) before calling detectors. Raise `-vips-detector-probe-size 640` when running `640x640` object detectors so small objects are not lost before inference. `EmbedModel` and `ClassifyModel` implement `imagor.MetadataAnnotatorMaxSide` and request `3x` the model input size on the long side, so libvips downscales large `/meta` images before pixel export and never upscales smaller ones.
- **Caching.** Set `-vision-cache-size 500` (and optionally `-vision-cache-ttl 1h`) to cache detector and annotator results. Detectors key on `imagePath`, and `draw_detections()`, `redact()`, and `redact_oval()` bypass the cache. Annotators key on a SHA-256 hash of the processed pixel buffer, image dimensions, and filter arguments, so different crops or `classify(k)` arguments never collide.
- **Threading.** `-vision-threads` defaults to `1` per session so concurrent imagor requests do not oversubscribe CPU cores. Increase it only if request concurrency is low and you want lower single-request latency.
