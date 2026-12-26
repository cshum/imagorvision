package imagorvision

import (
	"slices"

	"github.com/cshum/imagor"
)

const maxNMSProposals = 2048

func regionArea(r imagor.DetectorRegion) float64 {
	return max(0.0, r.Right-r.Left) * max(0.0, r.Bottom-r.Top)
}

func iouWithAreas(a imagor.DetectorRegion, areaA float64, b imagor.DetectorRegion, areaB float64) float64 {
	interW := min(a.Right, b.Right) - max(a.Left, b.Left)
	interH := min(a.Bottom, b.Bottom) - max(a.Top, b.Top)
	if interW <= 0 || interH <= 0 {
		return 0
	}
	interArea := interW * interH
	union := areaA + areaB - interArea
	if union <= 0 {
		return 0
	}
	return interArea / union
}

func iou(a, b imagor.DetectorRegion) float64 {
	return iouWithAreas(a, regionArea(a), b, regionArea(b))
}

// nms performs class-aware non-maximum suppression on regions sorted by
// descending Score. If iouThreshold <= 0, regions are returned sorted without
// suppression.
func nms(regions []imagor.DetectorRegion, iouThreshold float64) []imagor.DetectorRegion {
	if len(regions) == 0 {
		return nil
	}

	sorted := slices.Clone(regions)
	sortRegionsByScore(sorted)

	if iouThreshold <= 0 {
		return sorted
	}
	if len(sorted) > maxNMSProposals {
		sorted = sorted[:maxNMSProposals]
	}

	kept := make([]imagor.DetectorRegion, 0, len(sorted))
	keptAreas := make([]float64, 0, len(sorted))
	for _, cand := range sorted {
		candArea := regionArea(cand)
		suppressed := false
		for i, prev := range kept {
			if prev.Name == cand.Name && iouWithAreas(prev, keptAreas[i], cand, candArea) > iouThreshold {
				suppressed = true
				break
			}
		}
		if !suppressed {
			kept = append(kept, cand)
			keptAreas = append(keptAreas, candArea)
		}
	}
	return kept
}
