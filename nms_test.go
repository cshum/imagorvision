package imagorvision

import (
	"testing"

	"github.com/cshum/imagor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestIoU(t *testing.T) {
	a := imagor.DetectorRegion{Left: 0.0, Top: 0.0, Right: 0.5, Bottom: 0.5}
	assert.InDelta(t, 1.0, iou(a, a), 1e-9)

	disjoint := imagor.DetectorRegion{Left: 0.6, Top: 0.6, Right: 0.9, Bottom: 0.9}
	assert.Equal(t, 0.0, iou(a, disjoint))

	halfOverlap := imagor.DetectorRegion{Left: 0.25, Top: 0.0, Right: 0.75, Bottom: 0.5}
	assert.InDelta(t, 1.0/3.0, iou(a, halfOverlap), 1e-9)

	empty := imagor.DetectorRegion{Left: 0.2, Top: 0.2, Right: 0.2, Bottom: 0.5}
	assert.Equal(t, 0.0, iou(a, empty))
}

func TestNMS(t *testing.T) {
	assert.Nil(t, nms(nil, 0.3))

	regions := []imagor.DetectorRegion{
		{Left: 0.1, Top: 0.1, Right: 0.4, Bottom: 0.4, Score: 0.7, Name: "face"},
		{Left: 0.11, Top: 0.11, Right: 0.41, Bottom: 0.41, Score: 0.95, Name: "face"},
		{Left: 0.11, Top: 0.11, Right: 0.41, Bottom: 0.41, Score: 0.8, Name: "person"},
		{Left: 0.6, Top: 0.6, Right: 0.9, Bottom: 0.9, Score: 0.85, Name: "face"},
	}

	got := nms(regions, 0.3)
	require.Len(t, got, 3)
	assert.Equal(t, 0.95, got[0].Score)
	assert.Equal(t, "face", got[0].Name)
	assert.Equal(t, 0.85, got[1].Score)
	assert.Equal(t, "face", got[1].Name)
	assert.Equal(t, 0.8, got[2].Score)
	assert.Equal(t, "person", got[2].Name)

	allSorted := nms(regions, 0)
	require.Len(t, allSorted, 4)
	assert.Equal(t, 0.95, allSorted[0].Score)
	assert.Equal(t, 0.7, allSorted[3].Score)

	t.Run("caps proposals at maxNMSProposals keeping highest scores", func(t *testing.T) {
		many := make([]imagor.DetectorRegion, maxNMSProposals+100)
		for i := range many {
			x := float64(i%100) * 0.009
			y := float64(i/100) * 0.009
			many[i] = imagor.DetectorRegion{
				Left:   x,
				Top:    y,
				Right:  x + 0.005,
				Bottom: y + 0.005,
				Score:  float64(i) / float64(len(many)),
				Name:   "obj",
			}
		}
		kept := nms(many, 0.45)
		assert.LessOrEqual(t, len(kept), maxNMSProposals)
		require.NotEmpty(t, kept)
		assert.InDelta(t, float64(len(many)-1)/float64(len(many)), kept[0].Score, 1e-9)
	})
}
