package imagorvision

import (
	"time"

	"go.uber.org/zap"
)

// Option configures a Detector or Annotator.
type Option interface {
	apply(*sessionConfig)
}

type optionFunc func(*sessionConfig)

func (f optionFunc) apply(c *sessionConfig) { f(c) }

// WithModelPath configures a Detector or Annotator to load its ONNX model from
// path on Startup. It clears any previously configured model bytes.
func WithModelPath(path string) Option {
	return optionFunc(func(c *sessionConfig) {
		c.modelPath = path
		c.modelBytes = nil
	})
}

// WithModelBytes configures a Detector or Annotator to load its ONNX model from
// memory on Startup. It clears any previously configured model path.
func WithModelBytes(data []byte) Option {
	return optionFunc(func(c *sessionConfig) {
		c.modelBytes = data
		c.modelPath = ""
	})
}

// WithThreads sets the ONNX Runtime intra-op thread count (default 1).
func WithThreads(n int) Option {
	return optionFunc(func(c *sessionConfig) {
		if n > 0 {
			c.intraOpThreads = n
		}
	})
}

// WithCacheSize sets the result cache size in entries (0 = disabled).
func WithCacheSize(n int) Option {
	return optionFunc(func(c *sessionConfig) {
		if n >= 0 {
			c.cacheSize = n
		}
	})
}

// WithCacheTTL sets the TTL for cached results (0 = no expiry).
func WithCacheTTL(ttl time.Duration) Option {
	return optionFunc(func(c *sessionConfig) {
		if ttl >= 0 {
			c.cacheTTL = ttl
		}
	})
}

// WithLogger sets the logger used by a Detector or Annotator (default: no-op).
func WithLogger(logger *zap.Logger) Option {
	return optionFunc(func(c *sessionConfig) {
		if logger != nil {
			c.logger = logger
		}
	})
}

// WithDebug enables debug timing logs on Detect and Annotate (default: false).
func WithDebug(debug bool) Option {
	return optionFunc(func(c *sessionConfig) {
		c.debug = debug
	})
}

func withInitError(err error) Option {
	return optionFunc(func(c *sessionConfig) {
		if err != nil && c.initErr == nil {
			c.initErr = err
		}
	})
}
