# Build from source and Go library guide

Use this guide to build `imagorvision` locally, embed detectors in a custom Go server, or implement a custom ONNX `Model`.

## Build from source

`imagorvision` requires `cgo`, `libvips`, and `libonnxruntime` with `pkg-config` metadata for `libonnxruntime`.

### macOS (Homebrew)

```bash
brew install vips onnxruntime pkg-config
make build
./bin/imagorvision -imagor-unsafe -vision-face-detector
```

### Linux (Docker)

The multi-stage [Dockerfile](../Dockerfile) builds on `ghcr.io/cshum/imagor-base`, downloads the verified ONNX Runtime `1.32.0` archive for `amd64` or `arm64`, writes `libonnxruntime.pc`, compiles `imagorvision`, and copies `libonnxruntime.so*` into the runtime image:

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

Place `imagorvision.WithVision` after `vipsconfig.WithVips` so the `vipsprocessor.Processor` already exists when detectors are attached:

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

### Construct detectors programmatically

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

Implement `imagorvision.Model` (and optionally `imagorvision.ModelConfigurator` to inspect `SessionInfo` input and output shapes at startup) and pass it to `imagorvision.NewDetector`. `Detector` owns session lifecycle, threading, caching, and region bounds validation so your model stays pure Go with no cgo code.
