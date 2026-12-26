package imagorvision

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"time"

	"github.com/cshum/imagor"
	"github.com/cshum/imagorvision/ort"
	"github.com/dgraph-io/ristretto/v2"
	"go.uber.org/zap"
)

type sessionConfig struct {
	modelPath      string
	modelBytes     []byte
	intraOpThreads int
	cacheSize      int
	cacheTTL       time.Duration
	initErr        error
	logger         *zap.Logger
	debug          bool
}

func newSessionConfig(opts ...Option) sessionConfig {
	c := sessionConfig{
		intraOpThreads: 1,
		logger:         zap.NewNop(),
	}
	for _, opt := range opts {
		if opt != nil {
			opt.apply(&c)
		}
	}
	return c
}

type sessionRunner[V any] struct {
	mu sync.RWMutex
	sessionConfig
	session *ort.Session
	cache   *ristretto.Cache[string, V]
}

func (r *sessionRunner[V]) startup(model any, preCheck func() error, logMsg string, extraFields ...zap.Field) error {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.session != nil {
		return nil
	}
	if r.initErr != nil {
		return r.initErr
	}
	if preCheck != nil {
		if err := preCheck(); err != nil {
			return err
		}
	}

	sess, err := r.openSession(model)
	if err != nil {
		return err
	}

	cache, err := newCache[V](r.cacheSize)
	if err != nil {
		_ = sess.Close()
		return err
	}

	r.session = sess
	r.cache = cache

	fields := make([]zap.Field, 0, len(extraFields)+2)
	fields = append(fields, extraFields...)
	fields = append(fields,
		zap.String("model_path", r.modelPath),
		zap.Int("intra_op_threads", r.intraOpThreads),
	)
	r.logger.Debug(logMsg, fields...)
	return nil
}

func (r *sessionRunner[V]) shutdown() error {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.cache != nil {
		r.cache.Close()
		r.cache = nil
	}
	if r.session != nil {
		err := r.session.Close()
		r.session = nil
		return err
	}
	return nil
}

func (r *sessionRunner[V]) cacheSet(key string, val V) {
	if r.cache == nil {
		return
	}
	if r.cacheTTL > 0 {
		r.cache.SetWithTTL(key, val, 1, r.cacheTTL)
	} else {
		r.cache.Set(key, val, 1)
	}
}

func (c *sessionConfig) openSession(model any) (*ort.Session, error) {
	if isNilInterface(model) {
		return nil, errors.New("imagorvision: model is nil")
	}

	sessOpts := ort.SessionOptions{
		IntraOpThreads: c.intraOpThreads,
	}

	var (
		sess *ort.Session
		err  error
	)
	switch {
	case c.modelPath != "":
		sess, err = ort.NewSessionFromFile(c.modelPath, sessOpts)
	case len(c.modelBytes) > 0:
		sess, err = ort.NewSessionFromBytes(c.modelBytes, sessOpts)
	default:
		if provider, ok := model.(defaultModelProvider); ok && len(provider.defaultModelBytes()) > 0 {
			sess, err = ort.NewSessionFromBytes(provider.defaultModelBytes(), sessOpts)
		} else {
			return nil, errors.New("imagorvision: neither model path nor model bytes configured")
		}
	}
	if err != nil {
		return nil, err
	}

	if cfg, ok := model.(ModelConfigurator); ok {
		info := SessionInfo{
			InputNames:   sess.InputNames(),
			InputShapes:  sess.InputShapes(),
			OutputNames:  sess.OutputNames(),
			OutputShapes: sess.OutputShapes(),
		}
		if err := cfg.Configure(info); err != nil {
			_ = sess.Close()
			return nil, err
		}
	}

	return sess, nil
}

func newCache[V any](size int) (*ristretto.Cache[string, V], error) {
	if size <= 0 {
		return nil, nil
	}
	if int64(size) > math.MaxInt64/10 {
		return nil, fmt.Errorf("imagorvision: cache size %d exceeds maximum", size)
	}
	cache, err := ristretto.NewCache(&ristretto.Config[string, V]{
		NumCounters:        int64(size) * 10,
		MaxCost:            int64(size),
		BufferItems:        64,
		IgnoreInternalCost: true,
	})
	if err != nil {
		return nil, fmt.Errorf("imagorvision: init cache: %w", err)
	}
	return cache, nil
}

func extractMemoryFrame0(blob *imagor.Blob) (buf []byte, width, height, bands int, ok bool) {
	if blob == nil {
		return nil, 0, 0, 0, false
	}
	raw, width, height, bands, ok := blob.Memory()
	expectedLen, valid := pixelBufferLen(width, height, bands)
	if !ok || !valid || len(raw) < expectedLen || len(raw)%expectedLen != 0 {
		return nil, 0, 0, 0, false
	}
	return raw[:expectedLen], width, height, bands, true
}

func isNilInterface(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map, reflect.Func, reflect.Chan:
		return rv.IsNil()
	default:
		return false
	}
}
