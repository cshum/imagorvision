package imagoronnx

import (
	"math"
	"sort"

	"github.com/cshum/imagor"
)

// iou computes the intersection-over-union of two bounding boxes.
func iou(a, b imagor.DetectorRegion) float64 {
	interLeft := math.Max(a.Left, b.Left)
	interTop := math.Max(a.Top, b.Top)
	interRight := math.Min(a.Right, b.Right)
	interBottom := math.Min(a.Bottom, b.Bottom)

	interW := interRight - interLeft
	interH := interBottom - interTop
	if interW <= 0 || interH <= 0 {
		return 0
	}
	interArea := interW * interH
	areaA := math.Max(0, a.Right-a.Left) * math.Max(0, a.Bottom-a.Top)
	areaB := math.Max(0, b.Right-b.Left) * math.Max(0, b.Bottom-b.Top)
	union := areaA + areaB - interArea
	if union <= 0 {
		return 0
	}
	return interArea / union
}

// nms performs class-aware non-maximum suppression on regions sorted by
// descending Score. Regions with different Name values do not suppress each
// other. If iouThreshold <= 0, regions are returned sorted without suppression.
func nms(regions []imagor.DetectorRegion, iouThreshold float64) []imagor.DetectorRegion {
	if len(regions) == 0 {
		return nil
	}

	sorted := make([]imagor.DetectorRegion, len(regions))
	copy(sorted, regions)
	sort.SliceStable(sorted, func(i, j int) bool {
		return sorted[i].Score > sorted[j].Score
	})

	if iouThreshold <= 0 {
		return sorted
	}

	kept := make([]imagor.DetectorRegion, 0, len(sorted))
	for _, cand := range sorted {
		suppressed := false
		for _, prev := range kept {
			if prev.Name == cand.Name && iou(prev, cand) > iouThreshold {
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cand)
		}
	}
	return kept
}
