# imagorvision

[![Test Status](https://github.com/cshum/imagorvision/workflows/test/badge.svg)](https://github.com/cshum/imagorvision/actions/workflows/test.yml)
[![Codecov](https://img.shields.io/codecov/c/github/cshum/imagorvision)](https://codecov.io/gh/cshum/imagorvision)
[![Docker Hub](https://img.shields.io/badge/docker-shumc/imagorvision-blue.svg)](https://hub.docker.com/r/shumc/imagorvision/)
[![Docs](https://img.shields.io/badge/docs-docs.imagor.net-white)](https://docs.imagor.net/imagorvision)

`imagorvision` adds ONNX Runtime face detection, object detection, image embeddings, and image classification to [imagor](https://github.com/cshum/imagor). It includes an embedded YuNet face detector for smart cropping and privacy redaction, and loads external ONNX models for object detection (YOLO, RT-DETR, and D-FINE), image embeddings (`embed()`), and image classification (`classify()`).

- **Face and object smart crop.** Detected faces and objects replace libvips attention heuristics as the smart crop anchor.
- **Privacy redaction.** Blur, pixelate, or fill detected regions with `redact()` and `redact_oval()`.
- **Bring your own ONNX model.** Mount any supported `.onnx` file for object detection, embeddings, or classification without rebuilding the image.
- **Metadata API.** Inspect detected bounding boxes, image embeddings (`embed()`), and classification labels (`classify()`) through imagor `/meta`.
- **Self-hosted.** Inference runs locally on CPU through ONNX Runtime with no third-party API calls.

`imagorvision` implements the imagor [`Detector`](https://github.com/cshum/imagor/blob/master/detector.go) and [`MetadataAnnotator`](https://github.com/cshum/imagor/blob/master/annotator.go) interfaces, so imagor loaders, storages, result storage, signing, resizing, and filters work unchanged.

## Quick start

Start the server. The embedded YuNet face detector is enabled by default:

```bash
docker run -p 8000:8000 shumc/imagorvision -imagor-unsafe
```

Original image:

```text
https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
```

Open these URLs after starting the server:

```text
http://localhost:8000/unsafe/500x250/smart/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:draw_detections()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact(pixelate)/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact(black)/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact_oval()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
```

| Smart crop (`500x250/smart`) | Draw detections (`draw_detections()`) |
|---|---|
| ![smart crop](testdata/demo-smart-crop.jpg) | ![draw detections](testdata/demo-draw-detections.jpg) |

| Redact blur (`redact()`) | Redact pixelate (`redact(pixelate)`) |
|---|---|
| ![redact blur](testdata/demo-redact-blur.jpg) | ![redact pixelate](testdata/demo-redact-pixelate.jpg) |

| Redact solid black (`redact(black)`) | Redact oval blur (`redact_oval()`) |
|---|---|
| ![redact black](testdata/demo-redact-black.jpg) | ![redact oval blur](testdata/demo-redact-oval.jpg) |

## Object detection

Mount a directory containing any supported ONNX object model (YOLO, RT-DETR, or D-FINE) and pass `-vision-object-model`. `imagorvision` detects the model architecture, input size, and default score threshold automatically. The embedded face detector stays enabled alongside `-vision-object-model` by default:

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  shumc/imagorvision \
  -imagor-unsafe \
  -vips-detector-probe-size 640 \
  -vision-object-model /models/yolo11n.onnx
```

Face and object regions merge with distinct colors per class in `draw_detections()`. To run object detection without face detection, pass `-vision-disable-face-detector` or set `VISION_DISABLE_FACE_DETECTOR=1`.

| Face and object detections (`500x738/filters:draw_detections()`) |
|---|
| ![face and object detections](testdata/demo-objects.jpg) |

See the [ONNX models guide](docs/models.md) for model formats, custom label files, class filtering, and threshold tuning.

## Filters

`imagorvision` drives the built-in imagor detection filters. See the [imagor filters reference](https://docs.imagor.net/filters) for all image filters.

- `draw_detections()` draws color-coded bounding boxes for all detected regions. Each class name hashes to a consistent color.
- `redact([mode[, strength]])` obscures all regions returned by active detectors. `mode` accepts `blur` (default, sigma `15`), `pixelate` (block size `10`), or any color name or hex value such as `black`, `white`, or `ff0000`.
- `redact_oval([mode[, strength]])` applies an elliptical mask with the same modes and defaults as `redact()`.

When `-vision-object-model` is set, `redact()` and `redact_oval()` obscure both faces and objects. Pass `-vision-disable-face-detector` for object-only redaction.

## Metadata

Prepend [`/meta`](https://docs.imagor.net/metadata-and-exif) to inspect detected regions as JSON in output-image pixel coordinates. Detection runs only when the URL requests `smart`, `draw_detections()`, `redact()`, or `redact_oval()`:

```text
http://localhost:8000/unsafe/meta/smart/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
```

```json
{
  "format": "jpeg",
  "content_type": "image/jpeg",
  "width": 2000,
  "height": 2950,
  "detected_regions": [
    { "left": 1227, "top": 704, "right": 1367, "bottom": 894, "score": 0.932, "name": "face" },
    { "left": 667, "top": 645, "right": 815, "bottom": 831, "score": 0.9118, "name": "face" },
    { "left": 1127, "top": 639, "right": 1685, "bottom": 2513, "score": 0.896, "name": "person" },
    { "left": 272, "top": 574, "right": 1018, "bottom": 2728, "score": 0.8711, "name": "person" }
  ]
}
```

### Metadata annotations

Pass `-vision-embed-model` or `-vision-classify-model` to enable ONNX metadata annotators on `/meta` requests. Annotators run only when the URL includes `filters:embed()` or `filters:classify([top_k])`.

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  shumc/imagorvision \
  -imagor-unsafe \
  -vision-embed-model /models/clip-vit-b32-vision.onnx \
  -vision-classify-model /models/mobilenetv3.onnx \
  -vision-classify-labels /models/imagenet_classes.txt
```

```text
http://localhost:8000/unsafe/meta/filters:embed():classify(2)/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
```

```json
{
  "format": "jpeg",
  "content_type": "image/jpeg",
  "width": 2000,
  "height": 2950,
  "annotations": {
    "embed": {
      "dimensions": 512,
      "values": [0.0214, -0.0481, 0.0156]
    },
    "classify": [
      { "name": "suit", "score": 0.7421 },
      { "name": "tie", "score": 0.1183 }
    ]
  }
}
```

`annotations.embed.values` is truncated above; the response returns all `dimensions` floats. You can combine `smart` with metadata annotators in one request, such as `/unsafe/meta/smart/filters:embed()/people.jpg`, to return both `detected_regions` and `annotations`.

## Configuration

The table below lists `imagorvision` flags and environment variables. See the [imagor configuration reference](https://docs.imagor.net/configuration) for shared server and libvips flags, including `-vips-detector-probe-size` (default `400`).

| Flag | Env var | Default | Description |
|---|---|---|---|
| `-vision-disable-face-detector` | `VISION_DISABLE_FACE_DETECTOR` | `false` | Disable ONNX YuNet face detection. |
| `-vision-face-model` | `VISION_FACE_MODEL` | `""` | Custom YuNet ONNX file path. Defaults to the embedded YuNet model unless face detection is disabled. |
| `-vision-face-score-threshold` | `VISION_FACE_SCORE_THRESHOLD` | `0.6` | Minimum face confidence score in `[0, 1]`. |
| `-vision-face-iou-threshold` | `VISION_FACE_IOU_THRESHOLD` | `0.3` | Face NMS IoU threshold in `[0, 1]`. |
| `-vision-object-model` | `VISION_OBJECT_MODEL` | `""` | Path to an ONNX object detection model. |
| `-vision-object-type` | `VISION_OBJECT_TYPE` | `auto` | Architecture (`auto`, `rtdetr`, `dfine`, `yolox`, `yolov8`, `yolov9`, `yolo11`, `yolo12`, `yolov5`, `yolov10`). |
| `-vision-object-labels` | `VISION_OBJECT_LABELS` | `""` | Path to a newline-delimited class labels file (defaults to COCO-80). |
| `-vision-object-input-size` | `VISION_OBJECT_INPUT_SIZE` | `0` | Square input size in pixels (`0` auto-detects static shape or defaults to `640`). |
| `-vision-object-score-threshold` | `VISION_OBJECT_SCORE_THRESHOLD` | `-1` | Minimum object confidence score in `[0, 1]` (`-1` uses `0.5` for RT-DETR and D-FINE, `0.25` for YOLO). |
| `-vision-object-iou-threshold` | `VISION_OBJECT_IOU_THRESHOLD` | `0.45` | YOLO NMS IoU threshold in `[0, 1]`. |
| `-vision-object-classes` | `VISION_OBJECT_CLASSES` | `""` | Comma-separated class name allowlist (case-insensitive). |
| `-vision-embed-model` | `VISION_EMBED_MODEL` | `""` | Path to a single-input ONNX image embedding model (`filters:embed()`). |
| `-vision-embed-input-size` | `VISION_EMBED_INPUT_SIZE` | `0` | Square input size in pixels (`0` auto-detects static shape or defaults to `224`). |
| `-vision-embed-preprocess` | `VISION_EMBED_PREPROCESS` | `clip` | Preprocessing preset (`imagenet`, `clip`, `siglip`, `raw`). |
| `-vision-embed-output` | `VISION_EMBED_OUTPUT` | `""` | Optional ONNX output tensor name (auto-selected when empty). |
| `-vision-embed-disable-normalize` | `VISION_EMBED_DISABLE_NORMALIZE` | `false` | Disable L2 unit normalization on embedding vectors. |
| `-vision-classify-model` | `VISION_CLASSIFY_MODEL` | `""` | Path to a single-input ONNX image classification model (`filters:classify()`). |
| `-vision-classify-labels` | `VISION_CLASSIFY_LABELS` | `""` | Path to a newline-delimited class labels file (`class_N` fallback when empty). |
| `-vision-classify-input-size` | `VISION_CLASSIFY_INPUT_SIZE` | `0` | Square input size in pixels (`0` auto-detects static shape or defaults to `224`). |
| `-vision-classify-preprocess` | `VISION_CLASSIFY_PREPROCESS` | `imagenet` | Preprocessing preset (`imagenet`, `clip`, `siglip`, `raw`). |
| `-vision-classify-output` | `VISION_CLASSIFY_OUTPUT` | `""` | Optional ONNX output tensor name (auto-selected when empty). |
| `-vision-classify-activation` | `VISION_CLASSIFY_ACTIVATION` | `softmax` | Output score activation (`softmax`, `sigmoid`, `none`). |
| `-vision-classify-top-k` | `VISION_CLASSIFY_TOP_K` | `5` | Default number of top predictions returned (max `1000`). |
| `-vision-classify-score-threshold` | `VISION_CLASSIFY_SCORE_THRESHOLD` | `0` | Minimum classification score in `[0, 1]` (`0` disables threshold filtering). |
| `-vision-threads` | `VISION_THREADS` | `1` | ONNX Runtime intra-op threads per session. |
| `-vision-cache-size` | `VISION_CACHE_SIZE` | `0` | Per-detector or per-annotator result cache capacity in entries (`0` disables caching). |
| `-vision-cache-ttl` | `VISION_CACHE_TTL` | `0` | Result cache TTL (`0` keeps entries until evicted by capacity). |

## Guides

- Read the [ONNX models guide](docs/models.md) for supported architectures, preprocessing presets, custom labels, class filtering, and probe sizing.
- Read the [build from source and Go library guide](docs/development.md) for local builds, Go API usage, custom `Model` and `AnnotatorModel` implementations, and tests.

## License

`imagorvision` is licensed under the [MIT License](LICENSE). The embedded `models/face_detection_yunet_2023mar.onnx` face model comes from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) under the MIT License.
