# Build from source and Go library guide

Use this guide to build `imagorvision` locally, embed detectors and metadata annotators in a custom Go server, or implement a custom ONNX `Model` or `AnnotatorModel`.

## Build from source

`imagorvision` requires `cgo`, `libvips`, and `libonnxruntime` with `pkg-config` metadata.

### macOS (Homebrew)

```bash
brew install vips onnxruntime pkg-config
make build
./bin/imagorvision -imagor-unsafe
```

### Linux (Docker)

The multi-stage [Dockerfile](../Dockerfile) builds on `ghcr.io/cshum/imagor-base` and downloads the SHA-256-verified ONNX Runtime `1.32.0` archive for `amd64` or `arm64`. It writes `libonnxruntime.pc`, compiles `imagorvision`, and copies `libonnxruntime.so*` into the runtime image:

```bash
make docker-dev-build
make docker-dev-run
```

## Run tests

Run the full test suite with the race detector and strict cgo pointer checks:

```bash
go vet ./...
GOEXPERIMENT=cgocheck2 go test -race -count=1 ./...
```

Run tests inside the Linux builder container:

```bash
docker build --target builder -t imagorvision-test .
docker run --rm imagorvision-test go test -race -v ./...
```

## Go library usage

### Wire into `config.CreateServer`

Place `imagorvision.WithVision` after `vipsconfig.WithVips` so the `vipsprocessor.Processor` already exists when it attaches detectors and metadata annotators:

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

### Construct detectors in Go

Use `NewYuNetDetector` and `NewObjectDetector` for default model settings:

```go
faceDetector := imagorvision.NewYuNetDetector(
	imagorvision.WithThreads(2),
	imagorvision.WithCacheSize(500),
)

objectDetector := imagorvision.NewObjectDetector(
	"/models/yolo11n.onnx",
	imagorvision.WithThreads(2),
)
```

To customize model thresholds, classes, or architecture, pass `NewYuNetModel(...)` or `NewObjectModel(...)` to `NewDetector`. `NewYuNetModel` loads the embedded YuNet weights automatically unless you override them with `WithModelPath`:

```go
faceDetector := imagorvision.NewDetector(
	imagorvision.NewYuNetModel(
		imagorvision.WithYuNetScoreThreshold(0.7),
		imagorvision.WithYuNetIoUThreshold(0.3),
	),
	imagorvision.WithThreads(2),
)

objectDetector := imagorvision.NewDetector(
	imagorvision.NewObjectModel(
		imagorvision.WithObjectType(imagorvision.ObjectAuto),
		imagorvision.WithObjectScoreThreshold(0.35),
		imagorvision.WithObjectClasses("person", "car"),
	),
	imagorvision.WithModelPath("/models/dfine_s_coco.onnx"),
)
```

### Implement a custom ONNX `Model`

Implement `imagorvision.Model` and pass it to `imagorvision.NewDetector`. Implement `imagorvision.ModelConfigurator` as well if your model needs to inspect `SessionInfo` input and output shapes at startup. `Detector` manages session lifecycle, threading, caching, and region bounds validation, so your model stays pure Go with no cgo code.

### Construct metadata annotators in Go

Use `NewEmbedAnnotator` and `NewClassifyAnnotator` for default model settings, or pass `NewEmbedModel(...)` and `NewClassifyModel(...)` to `NewAnnotator` to customize preprocessing, labels, activation, or filter name:

```go
embedAnnotator := imagorvision.NewEmbedAnnotator(
	"/models/clip-vit-b32-vision.onnx",
	imagorvision.WithThreads(2),
	imagorvision.WithCacheSize(500),
)

classifyAnnotator := imagorvision.NewAnnotator(
	"classify",
	imagorvision.NewClassifyModel(
		imagorvision.WithClassifyPreprocess(imagorvision.PreprocessImageNet),
		imagorvision.WithClassifyActivation(imagorvision.ActivationSoftmax),
		imagorvision.WithClassifyLabelsFile("/models/imagenet_classes.txt"),
		imagorvision.WithClassifyTopK(5),
		imagorvision.WithClassifyScoreThreshold(0.05),
	),
	imagorvision.WithModelPath("/models/mobilenetv3.onnx"),
	imagorvision.WithThreads(2),
)
```

Wire annotators into `imagor.New` with `imagor.WithMetadataAnnotators(embedAnnotator, classifyAnnotator)` or into `vipsprocessor.NewProcessor` with `vipsprocessor.WithMetadataAnnotators(...)`.

### Implement a custom ONNX `AnnotatorModel`

Implement `imagorvision.AnnotatorModel` and pass it to `imagorvision.NewAnnotator`. Implement `imagorvision.ModelConfigurator` as well if your model inspects `SessionInfo` input and output shapes during `Startup`. `Annotator` handles session lifecycle, threading, pixel-buffer validation, and content-hashed caching, so your model stays pure Go with no cgo code. If your model does not need full-resolution pixels, implement `MaxSide() int` (`imagor.MetadataAnnotatorMaxSide`) so `imagor` downscales large `/meta` images before pixel export. If your annotation value contains slices, maps, or pointers, implement `Clone() any` so cached values stay isolated from caller mutations.
