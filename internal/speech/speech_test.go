package speech

import (
	"math"
	"slices"
	"testing"
)

func TestMelTiles(t *testing.T) {
	// A second tile with only one valid frame must have zero convolution padding.
	x := make([]float32, 101*160)
	a, n := mel(x)
	if n != 101 || len(a) != 25600 {
		t.Fatal(n, len(a))
	}
	for j := range 128 {
		if a[j*100] != -1.5 || a[12800+j*100] != -1.5 || a[12800+j*100+1] != 0 {
			t.Fatal("tile padding", j)
		}
	}
	x[8000] = 1
	b, _ := mel(x)
	if slices.Max(b) <= -1.5 || math.IsNaN(float64(slices.Max(b))) {
		t.Fatal("invalid impulse spectrum")
	}
}

func TestSpeechDimensions(t *testing.T) {
	m := matrix{p: 1024, n: 8, k: 256}
	if m.rows(2, 3).p != 3072 || m.reshape(128).n != 16 {
		t.Fatal(m)
	}
	for _, invalid := range []func(){func() { m.rows(-1, 1) }, func() { m.rows(7, 2) }, func() { m.reshape(3) }} {
		var err error
		func() { defer catch(&err); invalid() }()
		if err == nil {
			t.Fatal("accepted invalid shape")
		}
	}
}
