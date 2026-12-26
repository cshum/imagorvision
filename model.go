package imagoronnx

import (
	"fmt"
	"math"

	"github.com/cshum/imagor"
	"github.com/cshum/imagoronnx/ort"
)

// SessionInfo describes the loaded ONNX model's input and output metadata.
type SessionInfo struct {
	InputNames  []string
	InputShapes [][]int64
	OutputNames []string
}

// ModelConfigurator is an optional interface implemented by Models that inspect
// session metadata or load auxiliary resources during Detector.Startup.
type ModelConfigurator interface {
	Configure(info SessionInfo) error
}

// PreprocessMeta records how the source pixel buffer was transformed into the
// model input canvas so Decode can map boxes back to normalized [0, 1]
// coordinates relative to the original image.
type PreprocessMeta struct {
	SrcWidth      int
	SrcHeight     int
	InputWidth    int
	InputHeight   int
	ScaleX        float64
	ScaleY        float64
	BoxNormWidth  int
	BoxNormHeight int
}

// Model defines the pure Go preprocessing and postprocessing logic for an ONNX
// detection model, separated from cgo session management in Detector.
type Model interface {
	// Prepare converts row-major sRGB/sRGBA pixels into model input tensors.
	Prepare(pixels []byte, width, height, bands int) ([]ort.Tensor, PreprocessMeta, error)
	// OutputNames returns the ONNX output tensor names to fetch during inference.
	OutputNames() []string
	// Decode converts raw ONNX output tensors into normalized DetectorRegions.
	Decode(outputs []ort.Tensor, meta PreprocessMeta) ([]imagor.DetectorRegion, error)
}

func clamp01(v float64) float64 {
	if v < 0 {
		return 0
	}
	if v > 1 {
		return 1
	}
	return v
}

func isFinite(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0)
}

func pixelBufferLen(width, height, bands int) (int, bool) {
	if width <= 0 || height <= 0 || bands < 3 {
		return 0, false
	}
	if width > math.MaxInt/height {
		return 0, false
	}
	pixels := width * height
	if pixels > math.MaxInt/bands {
		return 0, false
	}
	return pixels * bands, true
}

func validatePixels(prefix string, pixels []byte, width, height, bands int) error {
	expected, ok := pixelBufferLen(width, height, bands)
	if !ok {
		return fmt.Errorf("%s: invalid image dimensions %dx%dx%d", prefix, width, height, bands)
	}
	if len(pixels) < expected {
		return fmt.Errorf("%s: pixel buffer too short (%d < %d)", prefix, len(pixels), expected)
	}
	return nil
}

func normalizeRegion(left, top, right, bottom, score float64, name string) (imagor.DetectorRegion, bool) {
	if !isFinite(left) || !isFinite(top) || !isFinite(right) || !isFinite(bottom) {
		return imagor.DetectorRegion{}, false
	}
	left = clamp01(left)
	top = clamp01(top)
	right = clamp01(right)
	bottom = clamp01(bottom)
	if right <= left || bottom <= top {
		return imagor.DetectorRegion{}, false
	}
	if !isFinite(score) {
		score = 0
	} else {
		score = math.Round(score*10000) / 10000
	}
	return imagor.DetectorRegion{
		Left:   left,
		Top:    top,
		Right:  right,
		Bottom: bottom,
		Score:  score,
		Name:   name,
	}, true
}

func findTensor(outputs []ort.Tensor, name string) (ort.Tensor, bool) {
	for _, t := range outputs {
		if t.Name == name {
			return t, true
		}
	}
	return ort.Tensor{}, false
}
