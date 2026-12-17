//go:build hip && linux && amd64

package hip

import (
	"math"
	"os"
	"testing"
)

func TestArgmax(t *testing.T) {
	if os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("build quant.hsaco and enable HIP integration tests")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	for _, mapped := range []bool{false, true} {
		if err := p.SetMapped(mapped); err != nil {
			t.Fatal(err)
		}
		logits := make([]float32, maxFloats)
		for i := range logits {
			logits[i] = -5
		}
		check := func(want int) {
			t.Helper()
			if err := p.check("test scores", p.upload(p.scratch, &logits[0], 4*maxFloats, hostToDevice)); err != nil {
				t.Fatal(err)
			}
			// 直接注入分数，模拟真实投影前输入区的交接。
			p.mapped.pending = mapped
			got, err := p.selectToken()
			if want < 0 {
				if err == nil {
					t.Fatal("accepted non-finite scores")
				}
				return
			}
			if err != nil || got != want {
				t.Fatalf("mapped=%t got %d error %v want %d", mapped, got, err, want)
			}
		}
		check(0)
		logits[maxFloats-1] = -1
		check(maxFloats - 1)
		logits[16384] = -1
		check(16384)
		logits[63] = -1
		check(63)
		for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
			logits[12345] = float32(bad)
			check(-1)
		}
	}
}
