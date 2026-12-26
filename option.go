package imagorvision

import (
	"time"

	"go.uber.org/zap"
)

// Option is a functional option for Detector.
type Option func(*Detector)

// WithModelPath configures Detector to load its ONNX model from path on Startup.
// It clears any previously configured model bytes.
func WithModelPath(path string) Option {
	return func(d *Detector) {
		d.modelPath = path
		d.modelBytes = nil
	}
}

// WithModelBytes configures Detector to load its ONNX model from memory on Startup.
// It clears any previously configured model path.
func WithModelBytes(data []byte) Option {
	return func(d *Detector) {
		d.modelBytes = data
		d.modelPath = ""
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
