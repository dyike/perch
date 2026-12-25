//go:build hip && linux && amd64

package hip

import (
	"slices"
	"testing"
)

func TestFlashResetGDN(t *testing.T) {
	e := flashEngine{layers: make([]flashBlock, 48)}
	for _, i := range []int{0, 46} {
		b := &e.layers[i]
		base := uintptr(100 * i)
		b.g = &DenseGDN{state: base + 1, history: base + 2}
		e.initialGDN[i].state, e.initialGDN[i].history = b.g.state, b.g.history
		b.replay.prior = base + 3
		for j := range b.replay.history {
			b.replay.history[j] = base + 4 + uintptr(j)
		}
		// One fully accepted span and two rewinds to different prefixes.
		b.g.state, b.replay.prior = b.replay.prior, b.g.state
		for _, j := range []int{6, 0} {
			b.g.history, b.replay.history[j] = b.replay.history[j], b.g.history
		}
	}
	e.gdnChainLen[35] = 8
	e.gdnChainReset[0] = true
	e.resetGDN()
	e.resetGDN()
	if e.gdnChainLen != [36]uint32{} || e.gdnChainReset != [36]bool{} {
		t.Fatal("stale GDN chain")
	}
	for _, i := range []int{0, 46} {
		b := &e.layers[i]
		base := uintptr(100 * i)
		if b.g.state != base+1 || b.g.history != base+2 || b.replay.prior != base+3 {
			t.Fatalf("layer %d: stale graph pointers", i)
		}
		slots := b.replay.history
		slices.Sort(slots[:])
		for j, ptr := range slots {
			if ptr != base+4+uintptr(j) {
				t.Fatalf("layer %d: lost replay slot %d", i, j)
			}
		}
	}
}

func TestFlashSketchWidth(t *testing.T) {
	const upper = flashSketchFastRows
	window := make([]int, 17)
	window[0] = upper
	for _, tc := range []struct {
		name   string
		anchor int
		recent []int
		want   uint32
	}{
		{"empty", upper - 1, nil, flashSketchFastRows},
		{"upper anchor", upper, nil, flashSketchRows},
		{"separator", 220, []int{flashSketchRows - 1, 220}, flashSketchRows},
		{"window start", 2, window[:16], flashSketchRows},
		{"expired", 2, window, flashSketchFastRows},
		{"outside sketch", 2, []int{flashSketchRows}, flashSketchFastRows},
	} {
		if got := flashSketchWidth(tc.anchor, tc.recent); got != tc.want {
			t.Errorf("%s: width=%d want %d", tc.name, got, tc.want)
		}
	}
}

func TestFlashGDNCommit(t *testing.T) {
	var e flashEngine
	var c flashGraphCtrl
	step := func(n uint32, verify bool, mode, bank, want uint32) {
		t.Helper()
		prior := e.chainOffset
		length := e.gdnChainLen[0]
		e.planGDN(&c, n, verify)
		write := prior + length*gdnChainStride
		if mode == gdnCommitPrior {
			write = bank
		}
		if c.chainRead != prior || c.chainWrite != write || c.gdnFlushState != mode || c.gdnChainLen != length {
			t.Fatalf("n=%d verify=%t ctrl=%+v", n, verify, c)
		}
		e.finishGDN(&c, n)
		for i, v := range e.gdnChainLen {
			if e.chainOffset != bank || v != want {
				t.Fatalf("layer=%d bank=%d length=%d", i, e.chainOffset, v)
			}
		}
	}
	for i := range e.gdnChainReset {
		e.gdnChainReset[i] = true
	}
	step(8, true, 0, 0, 8)
	step(4, true, 0, 0, 12)
	if c.gdnChainReset != 1 {
		t.Fatal("lost pending reset")
	}
	step(7, true, gdnCommitPrior, gdnBankFloats, 7)
	if e.gdnChainReset != [36]bool{} {
		t.Fatal("reset survived prior chain commit")
	}
	// Keep just one row of the new batch after a rejection.
	for i := range e.gdnChainLen {
		e.gdnChainLen[i] -= 6
	}
	step(8, true, 0, gdnBankFloats, 9)
	step(4, true, gdnCommitPrior, 0, 4)
	step(7, true, 0, 0, 11)
	step(1, false, gdnCommitBatch, 0, 0)
	step(8, true, 0, 0, 8)
	step(8, true, gdnCommitPrior, gdnBankFloats, 8)
	e.resetGDN()
	step(1, false, 0, 0, 1)
}
