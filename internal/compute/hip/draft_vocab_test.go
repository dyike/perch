//go:build hip && linux && amd64

package hip

import (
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
