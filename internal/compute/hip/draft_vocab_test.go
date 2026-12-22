//go:build hip && linux && amd64

package hip

import (
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

func TestDraftHistory(t *testing.T) {
	p := new(Packed)
	if err := p.SetDraftHan([]int{80000, 80001}); err != nil {
		t.Fatal(err)
	}
	history := []int{1, 40000, 40000, 40001, 248045, 80000, 2}
	p.SyncDraftHistory(history)
	check := func(id int, expected []float32, subset bool) {
		t.Helper()
		got, ok := p.draftSubset(id, nil)
		if ok != subset || !slices.Equal(got, expected) {
			t.Fatalf("anchor %d got %v %t", id, got, ok)
		}
	}
	want := []float32{40000, 40001, 248045, 80000, 80001}
	check(40001, want, true)
	check(80001, want, true)
	check(45000, nil, false)
	p.SyncDraftHistory(history)
	check(1, want, true)
	history = append(history, 45000, 248046)
	p.SyncDraftHistory(history)
	want = append(want, 45000, 248046)
	check(45000, want, true)
	history = append(history, 45001)
	p.SyncDraftHistory(history)
	check(1, nil, false)
	history = append(history, make([]int, 30)...)
	p.SyncDraftHistory(history)
	check(1, append(want, 45001), true)
	p.SyncDraftHistory(nil)
	check(1, nil, true)
	check(40001, nil, false)
	history = make([]int, draftExtraLimit+1)
	for i := range history {
		history[i] = 40000 + i
	}
	p.SyncDraftHistory(history)
	check(history[draftExtraLimit], nil, false)
	if got, ok := p.draftSubset(1, nil); !ok || len(got) != draftExtraLimit {
		t.Fatal("invalid size", len(got))
	}
}

func TestScriptHistory(t *testing.T) {
	const a = compute.QwenDraftPrefix
	d := &compute.DraftScripts{Trigger: make([]uint16, a+6), Group: make([]uint16, a+6), Special: []float32{a + 5}}
	d.Trigger[3] = 1
	d.Group[a], d.Group[a+1] = 1, 1
	d.IDs[0] = []float32{a, a + 1}
	p := new(Packed)
	p.SetDraftScripts(d)
	check := func(h []int, compact bool, want ...float32) {
		t.Helper()
		p.SyncDraftHistory(h)
		for _, anchor := range []int{1, a + 4} {
			got, ok := p.draftSubset(anchor, nil)
			if ok != compact || !slices.Equal(got, want) {
				t.Fatalf("len=%d got %v %v", len(h), got, ok)
			}
		}
	}
	check([]int{1, a}, false)
	check([]int{1, a, 3}, true, a+5, a)
	check([]int{1, a, 3, a + 1}, true, a+5, a, a+1)
	h := []int{1, a, 3, a + 1, a + 2, 1}
	check(h, false)
	check(append(h, make([]int, 28)...), false)
	check(append(h, make([]int, 29)...), true, a+5, a, a+1, a+2)
	p.SyncDraftHistory(nil)
	check([]int{1, a + 5}, true, a+5)
}

// The predictor may miss an ID beyond its prefix. The target must still
// return that ID at any position in a multi-token verification batch.
func TestFlashNextDraftVocabulary(t *testing.T) {
	if os.Getenv("PERCH_TEST_MTP") != "1" {
		t.Skip("set PERCH_TEST_MTP=1")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	const cols = 2560
	const stride = cols / 32 * 34
	const last = maxFloats - 1
	w := compute.PackedMatrix{Kind: 8, Cols: cols, Rows: maxFloats, Data: make([]byte, maxFloats*stride)}
	// Scale 1.0 in the first Q8_0 block, with a single nonzero coefficient.
	for id, weight := range map[int]byte{131071: 16, last: 32} {
		copy(w.Data[id*stride:], []byte{0, 0x3c, weight})
	}
	if err := p.PreparePacked(w.Data); err != nil {
		t.Fatal(err)
	}
	x := make([]float32, cols*4)
	for i := range 4 {
		x[i*cols] = 1
	}
	for _, sample := range [][2]int{{131071, 131071}, {131072, last}, {last, last}} {
		got, prob, err := p.DraftToken(w, x[:cols], sample[0], nil)
		if err != nil || got != sample[1] || !(prob > 0.9 && prob <= 1) {
			t.Fatalf("anchor %d predicted %d p=%g err=%v", sample[0], got, prob, err)
		}
	}
	for n := 2; n <= 4; n++ {
		got, err := p.GreedyBatch(w, x[:n*cols])
		if err != nil || !slices.Equal(got, []int{last, last, last, last}[:n]) {
			t.Fatalf("target rows=%d got=%v err=%v", n, got, err)
		}
	}
}
