//go:build hip && linux && amd64

package qwen4

import (
	"math"
	"testing"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

type headProbe struct {
	*hip.Packed
	prefix compute.PackedMatrix
}

func (g *headProbe) DraftToken(w compute.PackedMatrix, x []float32, anchor int, recent []int) (int, float32, error) {
	if anchor >= g.prefix.Rows {
		return g.Packed.DraftToken(w, x, anchor, recent)
	}
	return g.ProbeDraftPrefix(g.prefix, x)
}

func TestDraftBlockEncoding(t *testing.T) {
	for i := 0; i < 0x7bff; i++ {
		mid := (halves[i] + halves[i+1]) / 2
		if got := scaleBits(mid); int(got) != i+i%2 {
			t.Fatalf("midpoint at %d rounded to %d", i, got)
		}
	}
	var x, got [256]float32
	for i := range x {
		x[i] = float32(i%16-8) * float32(i/32) / 128
	}
	want := x
	var b [144]byte
	encodeDraftBlock(b[:], x[:])
	unpack(q4k, b[:], got[:])
	for i, v := range got {
		if !(math.Abs(float64(v-want[i])) < .01) {
			t.Fatalf("index %d got %g want %g", i, v, want[i])
		}
	}
}
