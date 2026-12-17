//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 同一进程内交替测量，避免在共享显存机器上装入两份模型。
func TestDecodeExperts(t *testing.T) {
	if os.Getenv("PERCH_TEST_EXPERTS") != "1" {
		t.Skip("run scripts/test-decode-experts")
	}
	m, err := Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	m.DeviceDecode = true
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), RoutedExpertCount); err != nil || !ok {
		t.Fatalf("full preload: %v %v", ok, err)
	}
	run := func(ids []int, n int, fused bool) Result {
		t.Helper()
		p.SplitDecodeExperts = !fused
		before := p.FusedExpertCalls()
		r, err := m.RunIDs(ids, n)
		if err != nil {
			t.Fatal(err)
		}
		if len(r.IDs) != n {
			t.Fatalf("unexpected generated length %d", len(r.IDs))
		}
		calls := p.FusedExpertCalls() - before
		if fused && calls < uint64(40*(len(r.IDs)-1)) || !fused && calls != 0 {
			t.Fatalf("unexpected fused dispatch count %d", calls)
		}
		return r
	}
	for _, prefix := range [][]int{{1}, {1, 2, 3}} {
		p.SplitDecodeExperts = true
		a, err := m.Scores(prefix)
		if err != nil {
			t.Fatal(err)
		}
		p.SplitDecodeExperts = false
		before := p.FusedExpertCalls()
		b, err := m.Scores(prefix)
		if err != nil {
			t.Fatal(err)
		}
		if p.FusedExpertCalls()-before != uint64(len(prefix)*40) {
			t.Fatalf("missing expert calls %d", p.FusedExpertCalls()-before)
		}
		if len(a) != 248320 || len(b) != len(a) {
			t.Fatalf("unexpected logits: %d %d", len(a), len(b))
		}
		if !slices.Equal(a, b) {
			for i, v := range a {
				if v != b[i] {
					t.Fatalf("prefix %v logit %d split %g fused %g", prefix, i, v, b[i])
				}
			}
		}
		t.Logf("prefix %v matched %d logits", prefix, len(a))
	}
	river := os.Getenv("PERCH_RIVER")
	bridge := os.Getenv("PERCH_BRIDGE")
	for _, text := range []string{river, bridge, bridge + " " + bridge, bridge + " " + bridge + " " + bridge + " " + bridge} {
		ids, err := m.Encode(text)
		if err != nil {
			t.Fatal(err)
		}
		for i := -1; i <= 5; i++ {
			var base, fused Result
			if i%2 == 0 {
				base = run(ids, 16, false)
				fused = run(ids, 16, true)
			} else {
				fused = run(ids, 16, true)
				base = run(ids, 16, false)
			}
			if !slices.Equal(base.IDs, fused.IDs) {
				t.Fatalf("input=%d step=%d base=%v fused=%v", len(ids), i, base.IDs, fused.IDs)
			}
			if i > 0 {
				fmt.Printf("EXPERTS,%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n", len(ids), i, len(fused.IDs), base.First.Seconds()*1000, fused.First.Seconds()*1000, float64(len(base.IDs)-1)/base.Decode.Seconds(), float64(len(fused.IDs)-1)/fused.Decode.Seconds())
			}
		}
	}
}
