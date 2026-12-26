# imagorvision

`imagorvision` is an ONNX Runtime detector plugin for [imagor](https://github.com/cshum/imagor). It runs CPU inference through the official ONNX Runtime C API and implements the imagor [`Detector`](https://github.com/cshum/imagor/blob/master/detector.go) interface.

It includes an embedded YuNet face detector and object detection adapters for YOLO (`YOLOX`, `YOLOv8`, `YOLOv9`, `YOLO11`, `YOLO12`, `YOLOv5`, `YOLOv10`) as well as `RT-DETR` and `D-FINE`. Detected regions drive imagor smart cropping, `draw_detections()`, `redact()`, `redact_oval()`, and `/meta` responses.

## Quick start

Run the Docker image with the embedded YuNet face detector enabled:

```bash
docker run -p 8000:8000 ghcr.io/cshum/imagorvision -imagor-unsafe -vision-face-detector
```

Request smart crops, redactions, or metadata once the server is running:

```text
http://localhost:8000/unsafe/500x250/smart/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:draw_detections()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact_oval()/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
http://localhost:8000/unsafe/meta/smart/https://raw.githubusercontent.com/cshum/imagorvision/main/testdata/people.jpg
```

### Build from source

Install `libvips` and `onnxruntime` with `pkg-config` metadata for `libonnxruntime` before building locally. On macOS with Homebrew:

```bash
brew install vips onnxruntime pkg-config
make build
./bin/imagorvision -imagor-unsafe -vision-face-detector
```

## Embedded YuNet face detector

Pass `-vision-face-detector` to enable face detection using the embedded `models/face_detection_yunet_2023mar.onnx` model (227 KB). No external download is required.

Pass `-vision-face-model /path/to/yunet.onnx` to enable face detection with a custom YuNet export. Tune sensitivity with `-vision-face-score-threshold` (default `0.6`) and `-vision-face-iou-threshold` (default `0.3`).

## Object detection (YOLO, RT-DETR, D-FINE)

Pass `-vision-object-model` with a path to an ONNX object detection model. By default (`-vision-object-type auto`), `AutoObjectModel` inspects the model's input and output tensors at startup and selects the matching adapter:

- **YOLOX**: top-left BGR `[0, 255]` letterboxing with pad value `114`, multi-stride grid decoding (`[1, N, 5+C]`), and class-aware NMS.
- **YOLOv8 / YOLOv9 / YOLO11 / YOLO12**: centered RGB `[0, 1]` letterboxing, anchor-free decoding (`[1, 4+C, N]` or transposed `[1, N, 4+C]`), and class-aware NMS.
- **YOLOv5**: centered RGB `[0, 1]` letterboxing, multi-anchor decoding (`[1, N, 5+C]`), and class-aware NMS.
- **YOLOv10**: centered RGB `[0, 1]` letterboxing and end-to-end NMS-free decoding (`[1, N, 6]`).
- **RT-DETR / D-FINE**: supports both official PyTorch `export_onnx.py` outputs (`labels`, `boxes`, `scores` with optional `orig_target_sizes` input) and Hugging Face / Optimum outputs (`logits`, `pred_boxes` with `pixel_values` input).

Pass `-vision-object-type` to force a specific architecture (`auto`, `rtdetr`, `dfine`, `yolox`, `yolov8`, `yolov9`, `yolo11`, `yolo12`, `yolov5`, `yolov10`). Note: YOLOX models exported with dynamic output shapes must set `-vision-object-type yolox` (or `WithYOLOType(YOLOX)`) so YOLOX top-left BGR `[0, 255]` preprocessing is selected before inference.

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  ghcr.io/cshum/imagorvision \
  -imagor-unsafe \
  -vision-object-model /models/yolo11n.onnx \
  -vision-object-score-threshold 0.25 \
  -vision-object-iou-threshold 0.45 \
  -vision-object-classes person,dog,cat
```

By default, class IDs map to the 80 COCO labels. Pass `-vision-object-labels /models/labels.txt` with one class name per line to override the label table. You can enable `-vision-face-detector` and `-vision-object-model` at the same time; imagor runs all registered detectors and merges their regions.

## Configuration

Flags specific to `imagorvision` and their environment variable equivalents are listed below. See the [imagor configuration](https://github.com/cshum/imagor#configuration) documentation for shared server and libvips flags, including `-vips-detector-probe-size`.

| Flag | Env var | Default | Description |
|---|---|---|---|
| `-vision-face-detector` | `VISION_FACE_DETECTOR` | `false` | Enable ONNX YuNet face detection. |
| `-vision-face-model` | `VISION_FACE_MODEL` | `""` | Custom YuNet ONNX file path. Setting this enables face detection; empty uses the embedded model when `-vision-face-detector` is set. |
| `-vision-face-score-threshold` | `VISION_FACE_SCORE_THRESHOLD` | `0.6` | Minimum face confidence score in `[0, 1]`. |
| `-vision-face-iou-threshold` | `VISION_FACE_IOU_THRESHOLD` | `0.3` | IoU threshold for face non-maximum suppression. |
| `-vision-object-model` | `VISION_OBJECT_MODEL` | `""` | Path to an ONNX object detection model (YOLO, RT-DETR, or D-FINE). |
| `-vision-object-type` | `VISION_OBJECT_TYPE` | `"auto"` | Object detection model type (`auto`, `rtdetr`, `dfine`, `yolox`, `yolov8`, `yolov9`, `yolo11`, `yolo12`, `yolov5`, `yolov10`). |
| `-vision-object-labels` | `VISION_OBJECT_LABELS` | `""` | Path to a newline-delimited class labels file (defaults to COCO-80). |
| `-vision-object-input-size` | `VISION_OBJECT_INPUT_SIZE` | `0` | Square input dimension in pixels (`0` auto-detects static model shape or defaults to `640`). |
| `-vision-object-score-threshold` | `VISION_OBJECT_SCORE_THRESHOLD` | `0.5` | Minimum object confidence score in `[0, 1]`. |
| `-vision-object-iou-threshold` | `VISION_OBJECT_IOU_THRESHOLD` | `0.45` | IoU threshold for YOLO object non-maximum suppression in `[0, 1]`. |
| `-vision-object-classes` | `VISION_OBJECT_CLASSES` | `""` | Comma-separated class allowlist (case-insensitive). |
| `-vision-threads` | `VISION_THREADS` | `1` | ONNX Runtime intra-op thread count per session. |
| `-vision-cache-size` | `VISION_CACHE_SIZE` | `0` | Per-detector result cache capacity in entries. `0` disables caching. |
| `-vision-cache-ttl` | `VISION_CACHE_TTL` | `0` | Result cache TTL. `0` keeps entries until evicted by capacity. |

## Go library usage

Wire `WithVision` after `vipsconfig.WithVips` when building a custom imagor server binary:

```go
package main

import (
	"os"

	"github.com/cshum/imagor/config"
	"github.com/cshum/imagor/config/vipsconfig"
	"github.com/cshum/imagorvision"
)

func main() {
	server := config.CreateServer(
		os.Args[1:],
		vipsconfig.WithVips,
		imagorvision.WithVision,
	)
	if server != nil {
		server.Run()
	}
}
```

Or construct detectors programmatically and pass them to `vipsprocessor.WithDetector`:

```go
faceDetector := imagorvision.NewDetector(
	imagorvision.NewYuNetModel(
		imagorvision.WithYuNetScoreThreshold(0.6),
	),
	imagorvision.WithModelBytes(imagorvision.DefaultYuNetModelBytes()),
	imagorvision.WithThreads(2),
	imagorvision.WithCacheSize(500),
)

objectDetector := imagorvision.NewDetector(
	imagorvision.NewYOLOModel(
		imagorvision.WithYOLOScoreThreshold(0.25),
		imagorvision.WithYOLOClasses("person", "car"),
	),
	imagorvision.WithModelPath("/models/yolo11n.onnx"),
)
```

For default model settings, use the convenience constructors `imagorvision.NewYuNetDetector(...)`, `imagorvision.NewYOLODetector(modelPath, ...)`, and `imagorvision.NewRTDETRDetector(modelPath, ...)`. Use `imagorvision.NewAutoObjectModel(rtdetr, yolo)` to auto-detect between RT-DETR/D-FINE and YOLO at startup.

Implement the `imagorvision.Model` interface (and optionally `imagorvision.ModelConfigurator`) and pass it to `imagorvision.NewDetector` to integrate custom ONNX detection architectures without writing cgo code.

## Model license

The embedded face detection model at `models/face_detection_yunet_2023mar.onnx` comes from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) and is distributed under the MIT License.
