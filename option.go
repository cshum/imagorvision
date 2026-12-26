package imagoronnx

import (
	"time"

	"go.uber.org/zap"
)

// Option is a functional option for Detector.
type Option func(*Detector)

// WithModelPath configures Detector to load its ONNX model from path on Startup.
func WithModelPath(path string) Option {
	return func(d *Detector) {
		d.modelPath = path
	}
}

// WithModelBytes configures Detector to load its ONNX model from memory on Startup.
func WithModelBytes(data []byte) Option {
	return func(d *Detector) {
		d.modelBytes = data
	}
}

// WithThreads sets the ONNX Runtime intra-op thread count (default 1).
func WithThreads(n int) Option {
	return func(d *Detector) {
		if n > 0 {
			d.intraOpThreads = n
		}
	}
}

// WithInterOpThreads sets the ONNX Runtime inter-op thread count (default 1).
func WithInterOpThreads(n int) Option {
	return func(d *Detector) {
		if n > 0 {
			d.interOpThreads = n
		}
	}
}

// WithCacheSize sets the detection result cache size in entries (0 = disabled).
func WithCacheSize(n int) Option {
	return func(d *Detector) {
		if n >= 0 {
			d.cacheSize = n
		}
	}
}

// WithCacheTTL sets the TTL for cached detection results (0 = no expiry).
func WithCacheTTL(ttl time.Duration) Option {
	return func(d *Detector) {
		if ttl >= 0 {
			d.cacheTTL = ttl
		}
	}
}

// WithLogger sets the logger used by Detector (default: no-op).
func WithLogger(logger *zap.Logger) Option {
	return func(d *Detector) {
		if logger != nil {
			d.logger = logger
		}
	}
}

// WithDebug enables debug timing logs on Detect (default: false).
func WithDebug(debug bool) Option {
	return func(d *Detector) {
		d.debug = debug
	}
}

// WithScoreThreshold sets the confidence threshold on a YuNetModel or RTDETRModel.
func WithScoreThreshold(threshold float64) Option {
	return func(d *Detector) {
		switch m := d.model.(type) {
		case *YuNetModel:
			WithYuNetScoreThreshold(threshold)(m)
		case *RTDETRModel:
			WithRTDETRScoreThreshold(threshold)(m)
		}
	}
}

// WithIoUThreshold sets the NMS IoU threshold on a YuNetModel.
func WithIoUThreshold(threshold float64) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*YuNetModel); ok {
			WithYuNetIoUThreshold(threshold)(m)
		}
	}
}

// WithMaxInputSize caps the longest input edge before padding on a YuNetModel.
func WithMaxInputSize(size int) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*YuNetModel); ok {
			WithYuNetMaxInputSize(size)(m)
		}
	}
}

// WithInputSize sets the square input dimension on an RTDETRModel.
func WithInputSize(size int) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*RTDETRModel); ok {
			WithRTDETRInputSize(size)(m)
		}
	}
}

// WithLabels overrides the class label table on an RTDETRModel.
func WithLabels(labels []string) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*RTDETRModel); ok {
			WithRTDETRLabels(labels)(m)
		}
	}
}

// WithLabelsFile loads newline-delimited class labels on an RTDETRModel at Startup.
func WithLabelsFile(path string) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*RTDETRModel); ok {
			WithRTDETRLabelsFile(path)(m)
		}
	}
}

// WithClasses restricts detections to the specified class names on an RTDETRModel.
func WithClasses(classes ...string) Option {
	return func(d *Detector) {
		if m, ok := d.model.(*RTDETRModel); ok {
			WithRTDETRClasses(classes...)(m)
		}
	}
}
