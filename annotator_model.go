package imagorvision

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/cshum/imagorvision/ort"
)

const (
	defaultAnnotatorInputSize = 224
	defaultAnnotatorInputName = "pixel_values"
	// annotatorMaxSideFactor scales the square input size to the longest pixel
	// side requested from imagor. A 3x factor covers aspect ratios up to 3:1
	// (including 4:3, 3:2, 16:9, 21:9, and 3:1 panoramas) without shrinking the
	// short side below inputSize during center-crop or stretch preprocessing.
	annotatorMaxSideFactor = 3
)

type imageModelConfig struct {
	inputSize            int
	inputSizeConfigured  bool
	preprocess           PreprocessPreset
	defaultOutputName    string
	configuredOutputName string
	inputName            string
	outputName           string
}

func newImageModelConfig(preset PreprocessPreset, defaultOutput string) imageModelConfig {
	return imageModelConfig{
		inputSize:         defaultAnnotatorInputSize,
		preprocess:        preset,
		defaultOutputName: defaultOutput,
		inputName:         defaultAnnotatorInputName,
		outputName:        defaultOutput,
	}
}

func (c *imageModelConfig) setInputSize(size int) {
	if size > 0 {
		c.inputSize = size
		c.inputSizeConfigured = true
	} else if size == 0 {
		c.inputSize = defaultAnnotatorInputSize
		c.inputSizeConfigured = false
	}
}

func (c *imageModelConfig) setPreprocess(preset PreprocessPreset) {
	if preset >= PreprocessImageNet && preset <= PreprocessRaw {
		c.preprocess = preset
	}
}

func (c *imageModelConfig) setOutputName(name string) {
	c.configuredOutputName = name
	if name != "" {
		c.outputName = name
	} else {
		c.outputName = c.defaultOutputName
	}
}

func (c *imageModelConfig) effectiveInputSize() int {
	if c.inputSize > 0 {
		return c.inputSize
	}
	return defaultAnnotatorInputSize
}

// MaxSide returns the longest image side in pixels needed before preprocessing
// (3x the effective input size, or 0 if it overflows int).
func (c *imageModelConfig) MaxSide() int {
	size := c.effectiveInputSize()
	if size <= 0 || size > math.MaxInt/annotatorMaxSideFactor {
		return 0
	}
	return size * annotatorMaxSideFactor
}

func (c *imageModelConfig) effectiveInputName() string {
	if c.inputName != "" {
		return c.inputName
	}
	return defaultAnnotatorInputName
}

func (c *imageModelConfig) configureImageInput(prefix string, info SessionInfo) (string, int, error) {
	if len(info.InputNames) == 0 {
		return "", 0, fmt.Errorf("%s: model has no inputs", prefix)
	}
	if len(info.InputNames) > 1 {
		return "", 0, fmt.Errorf(
			"%s: model has %d inputs (%s); a single-input vision-only model is required",
			prefix,
			len(info.InputNames),
			strings.Join(info.InputNames, ", "),
		)
	}

	size := c.effectiveInputSize()
	if len(info.InputShapes) > 0 && len(info.InputShapes[0]) > 0 {
		shape := info.InputShapes[0]
		if len(shape) != 4 {
			return "", 0, fmt.Errorf("%s: unsupported input shape %v (expected 4D NCHW [1, 3, H, W])", prefix, shape)
		}
		if shape[0] >= 0 && shape[0] != 1 {
			return "", 0, fmt.Errorf("%s: unsupported static batch size %d in input shape %v (expected 1)", prefix, shape[0], shape)
		}
		if shape[1] >= 0 && shape[1] != 3 {
			return "", 0, fmt.Errorf("%s: unsupported static channel count %d in input shape %v (expected 3)", prefix, shape[1], shape)
		}
		var err error
		size, err = resolveSquareInputSize(prefix, shape[2], shape[3], size, c.inputSizeConfigured)
		if err != nil {
			return "", 0, err
		}
	} else if _, ok := tensorBufferLen(size, size); !ok {
		return "", 0, fmt.Errorf("%s: input size %d exceeds tensor allocation limits", prefix, size)
	}

	return info.InputNames[0], size, nil
}

func (c *imageModelConfig) configure(prefix string, info SessionInfo, preferredOutputs []string) error {
	inName, inSize, err := c.configureImageInput(prefix, info)
	if err != nil {
		return err
	}
	outName, err := select1DOr2DOutput(prefix, info, c.configuredOutputName, preferredOutputs)
	if err != nil {
		return err
	}
	c.inputName = inName
	c.inputSize = inSize
	c.outputName = outName
	return nil
}

func (c *imageModelConfig) prepareImageTensor(prefix string, pixels []byte, width, height, bands int) ([]ort.Tensor, error) {
	if err := validatePixels(prefix, pixels, width, height, bands); err != nil {
		return nil, err
	}
	size := c.effectiveInputSize()
	if _, ok := tensorBufferLen(size, size); !ok {
		return nil, fmt.Errorf("%s: input tensor dimensions %dx%d exceed allocation limits", prefix, size, size)
	}
	data := resizeNormalizedNCHW(pixels, width, height, bands, size, size, c.preprocess.spec())
	return []ort.Tensor{{
		Name:    c.effectiveInputName(),
		Shape:   []int64{1, 3, int64(size), int64(size)},
		Float32: data,
	}}, nil
}

func is1DOr2DOutputShape(shape []int64) bool {
	switch len(shape) {
	case 1:
		return shape[0] != 0
	case 2:
		return (shape[0] == 1 || shape[0] < 0) && shape[1] != 0
	default:
		return false
	}
}

func formatSessionOutputs(info SessionInfo) string {
	parts := make([]string, len(info.OutputNames))
	for i, name := range info.OutputNames {
		if i < len(info.OutputShapes) && len(info.OutputShapes[i]) > 0 {
			parts[i] = fmt.Sprintf("%s %v", name, info.OutputShapes[i])
		} else {
			parts[i] = name
		}
	}
	return strings.Join(parts, ", ")
}

func select1DOr2DOutput(prefix string, info SessionInfo, configuredName string, preferredNames []string) (string, error) {
	if len(info.OutputNames) == 0 {
		return "", fmt.Errorf("%s: model has no outputs", prefix)
	}
	shapeAt := func(i int) []int64 {
		if i >= 0 && i < len(info.OutputShapes) {
			return info.OutputShapes[i]
		}
		return nil
	}

	if configuredName != "" {
		idx := slices.Index(info.OutputNames, configuredName)
		if idx < 0 {
			return "", fmt.Errorf("%s: configured output %q not found (outputs: %s)", prefix, configuredName, formatSessionOutputs(info))
		}
		shape := shapeAt(idx)
		if len(shape) > 0 && !is1DOr2DOutputShape(shape) {
			return "", fmt.Errorf("%s: configured output %q has unsupported shape %v (expected 1D [D] or 2D [1, D])", prefix, configuredName, shape)
		}
		return configuredName, nil
	}

	for _, pref := range preferredNames {
		idx := slices.Index(info.OutputNames, pref)
		if idx < 0 {
			continue
		}
		shape := shapeAt(idx)
		if len(shape) == 0 || is1DOr2DOutputShape(shape) {
			return pref, nil
		}
	}

	for i, name := range info.OutputNames {
		shape := shapeAt(i)
		if len(shape) > 0 && is1DOr2DOutputShape(shape) {
			return name, nil
		}
	}

	if len(info.OutputNames) == 1 && len(shapeAt(0)) == 0 {
		return info.OutputNames[0], nil
	}

	return "", fmt.Errorf("%s: no compatible 1D or 2D output found (outputs: %s)", prefix, formatSessionOutputs(info))
}

func extract1DFloatVector(prefix string, outputs []ort.Tensor, outputName string) ([]float32, error) {
	t, ok := findTensor(outputs, outputName)
	if !ok {
		return nil, fmt.Errorf("%s: output tensor %q not found", prefix, outputName)
	}
	if t.Float32 == nil {
		return nil, fmt.Errorf("%s: output tensor %q is not float32", prefix, outputName)
	}

	var dim int64
	switch len(t.Shape) {
	case 1:
		dim = t.Shape[0]
	case 2:
		if t.Shape[0] != 1 {
			return nil, fmt.Errorf("%s: output tensor %q has unsupported batch size %d in shape %v (expected 1)", prefix, outputName, t.Shape[0], t.Shape)
		}
		dim = t.Shape[1]
	default:
		return nil, fmt.Errorf("%s: output tensor %q has unsupported shape %v (expected 1D or 2D)", prefix, outputName, t.Shape)
	}
	if dim <= 0 || dim > int64(math.MaxInt) {
		return nil, fmt.Errorf("%s: output tensor %q has invalid dimension in shape %v", prefix, outputName, t.Shape)
	}
	if len(t.Float32) != int(dim) {
		return nil, fmt.Errorf("%s: output tensor %q length %d does not match shape %v", prefix, outputName, len(t.Float32), t.Shape)
	}
	for i, v := range t.Float32 {
		if !isFinite(float64(v)) {
			return nil, fmt.Errorf("%s: output tensor %q contains non-finite value at index %d", prefix, outputName, i)
		}
	}
	return t.Float32, nil
}
