# imagoronnx

`imagoronnx` is an ONNX Runtime detector plugin for [imagor](https://github.com/cshum/imagor). It runs CPU inference through the official ONNX Runtime C API and implements the imagor [`Detector`](https://github.com/cshum/imagor/blob/master/detector.go) interface.

It includes an embedded YuNet face detector and an adapter for RT-DETR and D-FINE object detection models. Detected regions drive imagor smart cropping, `draw_detections()`, `redact()`, `redact_oval()`, and `/meta` responses.

## Quick start

Run the Docker image with the embedded YuNet face detector enabled:

```bash
docker run -p 8000:8000 ghcr.io/cshum/imagoronnx -imagor-unsafe -onnx-face-detector
```

Request smart crops, redactions, or metadata once the server is running:

```text
http://localhost:8000/unsafe/500x250/smart/https://raw.githubusercontent.com/cshum/imagoronnx/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:draw_detections()/https://raw.githubusercontent.com/cshum/imagoronnx/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact()/https://raw.githubusercontent.com/cshum/imagoronnx/main/testdata/people.jpg
http://localhost:8000/unsafe/500x250/smart/filters:redact_oval()/https://raw.githubusercontent.com/cshum/imagoronnx/main/testdata/people.jpg
http://localhost:8000/unsafe/meta/smart/https://raw.githubusercontent.com/cshum/imagoronnx/main/testdata/people.jpg
```

### Build from source

Install `libvips` and `onnxruntime` with `pkg-config` metadata for `libonnxruntime` before building locally. On macOS with Homebrew:

```bash
brew install vips onnxruntime pkg-config
make build
./bin/imagoronnx -imagor-unsafe -onnx-face-detector
```

## Embedded YuNet face detector

Pass `-onnx-face-detector` to enable face detection using the embedded `models/face_detection_yunet_2023mar.onnx` model (227 KB). No external download is required.

Pass `-onnx-face-model /path/to/yunet.onnx` to enable face detection with a custom YuNet export. Tune sensitivity with `-onnx-face-score-threshold` (default `0.6`) and `-onnx-face-iou-threshold` (default `0.3`).

## Object detection with RT-DETR or D-FINE

Pass `-onnx-object-model` with a path to an RT-DETR or D-FINE ONNX model. `RTDETRModel` detects both export formats at startup from the model's input and output tensors:

- Official PyTorch `export_onnx.py` exports take `images` (`[1, 3, H, W]` RGB float32 in `[0, 1]`) and optional `orig_target_sizes` (`[1, 2]` int64 `[width, height]`), and output `labels`, `boxes`, and `scores`.
- Hugging Face and Optimum exports take `pixel_values` (`[1, 3, H, W]` RGB float32 in `[0, 1]`), and output `logits` and `pred_boxes`.

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  ghcr.io/cshum/imagoronnx \
  -imagor-unsafe \
  -onnx-object-model /models/dfine_s_coco.onnx \
  -onnx-object-score-threshold 0.5 \
  -onnx-object-classes person,dog,cat
```

By default, class IDs map to the 80 COCO labels. Pass `-onnx-object-labels /models/labels.txt` with one class name per line to override the label table. You can enable `-onnx-face-detector` and `-onnx-object-model` at the same time; imagor runs all registered detectors and merges their regions.

## Configuration

Flags specific to `imagoronnx` and their environment variable equivalents are listed below. See the [imagor configuration](https://github.com/cshum/imagor#configuration) documentation for shared server and libvips flags, including `-vips-detector-probe-size`.

| Flag | Env var | Default | Description |
|---|---|---|---|
| `-onnx-face-detector` | `ONNX_FACE_DETECTOR` | `false` | Enable ONNX YuNet face detection. |
| `-onnx-face-model` | `ONNX_FACE_MODEL` | `""` | Custom YuNet ONNX file path. Setting this enables face detection; empty uses the embedded model when `-onnx-face-detector` is set. |
| `-onnx-face-score-threshold` | `ONNX_FACE_SCORE_THRESHOLD` | `0.6` | Minimum face confidence score in `[0, 1]`. |
| `-onnx-face-iou-threshold` | `ONNX_FACE_IOU_THRESHOLD` | `0.3` | IoU threshold for face non-maximum suppression. |
| `-onnx-object-model` | `ONNX_OBJECT_MODEL` | `""` | Path to an RT-DETR or D-FINE ONNX model. |
| `-onnx-object-labels` | `ONNX_OBJECT_LABELS` | `""` | Path to a newline-delimited class labels file (defaults to COCO-80). |
| `-onnx-object-input-size` | `ONNX_OBJECT_INPUT_SIZE` | `0` | Square input dimension in pixels (`0` auto-detects static model shape or defaults to `640`). |
| `-onnx-object-score-threshold` | `ONNX_OBJECT_SCORE_THRESHOLD` | `0.5` | Minimum object confidence score in `[0, 1]`. |
| `-onnx-object-classes` | `ONNX_OBJECT_CLASSES` | `""` | Comma-separated class allowlist (case-insensitive). |
| `-onnx-threads` | `ONNX_THREADS` | `1` | ONNX Runtime intra-op thread count per session. |
| `-onnx-cache-size` | `ONNX_CACHE_SIZE` | `0` | Per-detector result cache capacity in entries. `0` disables caching. |
| `-onnx-cache-ttl` | `ONNX_CACHE_TTL` | `0` | Result cache TTL. `0` keeps entries until evicted by capacity. |

## Go library usage

Wire `WithONNX` after `vipsconfig.WithVips` when building a custom imagor server binary:

```go
package main

import (
	"os"

	"github.com/cshum/imagor/config"
	"github.com/cshum/imagor/config/vipsconfig"
	"github.com/cshum/imagoronnx"
)

func main() {
	server := config.CreateServer(
		os.Args[1:],
		vipsconfig.WithVips,
		imagoronnx.WithONNX,
	)
	if server != nil {
		server.Run()
	}
}
```

Or construct detectors programmatically and pass them to `vipsprocessor.WithDetector`:

```go
faceDetector := imagoronnx.NewDetector(
	imagoronnx.NewYuNetModel(
		imagoronnx.WithYuNetScoreThreshold(0.6),
	),
	imagoronnx.WithModelBytes(imagoronnx.DefaultYuNetModelBytes()),
	imagoronnx.WithThreads(2),
	imagoronnx.WithCacheSize(500),
)

objectDetector := imagoronnx.NewDetector(
	imagoronnx.NewRTDETRModel(
		imagoronnx.WithRTDETRScoreThreshold(0.5),
		imagoronnx.WithRTDETRClasses("person", "car"),
	),
	imagoronnx.WithModelPath("/models/dfine_s_coco.onnx"),
)
```

For default model settings, use the convenience constructors `imagoronnx.NewYuNetDetector(...)` and `imagoronnx.NewRTDETRDetector(modelPath, ...)`.

Implement the `imagoronnx.Model` interface (and optionally `imagoronnx.ModelConfigurator`) and pass it to `imagoronnx.NewDetector` to integrate custom ONNX detection architectures without writing cgo code.

## Model license

The embedded face detection model at `models/face_detection_yunet_2023mar.onnx` comes from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo) and is distributed under the MIT License.
