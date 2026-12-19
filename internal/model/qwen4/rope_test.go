package qwen4

import (
	"math"
	"slices"
	"testing"
)

func TestRoPEGrowth(t *testing.T) {
	first := ropeTable(16384)[:16384*64]
	snapshot := slices.Clone(first)
	grown := ropeTable(131072)
	if !slices.Equal(snapshot, grown[:len(first)]) || !slices.Equal(snapshot, first) {
		t.Fatal("previous positions changed during growth")
	}
	for _, pos := range []int{16384, 32767, 65536, 131071} {
		for i := range 32 {
			sn, cs := math.Sincos(float64(pos) * math.Pow(1e7, -float64(i)/32))
			if grown[pos*64+i] != float32(sn) || grown[pos*64+i+32] != float32(cs) {
				t.Fatal(pos, i)
			}
		}
	}
}
