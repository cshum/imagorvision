package imagoronnx

import (
	"github.com/cshum/imagor"
	"github.com/cshum/imagoronnx/ort"
)

// PreprocessMeta records how the source pixel buffer was scaled and padded into
// the model input canvas so Decode can map boxes back to normalized [0, 1]
// coordinates relative to the original image.
type PreprocessMeta struct {
	SrcWidth    int
	SrcHeight   int
	InputWidth  int
	InputHeight int
	ScaleX      float64
	ScaleY      float64
	PadLeft     float64
	PadTop      float64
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

// sessionConfigurator is an optional internal hook called during Detector.Startup
// so models can adapt to the loaded ONNX graph's input names/shapes or load
// auxiliary files (such as label maps) lazily.
type sessionConfigurator interface {
	configureSession(sess *ort.Session) error
}
