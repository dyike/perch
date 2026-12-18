package qwen4

import (
	"context"
	"errors"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

type slotRecorder struct{ released []int }

func (g *slotRecorder) ReleaseSequence(i int) error   { g.released = append(g.released, i); return nil }
func (*slotRecorder) UseSequences([]int, []int) error { panic("unexpected GPU call") }
func (*slotRecorder) GreedyBatch(compute.PackedMatrix, []float32) ([]int, error) {
	panic("unexpected GPU call")
}

func TestBatchCache(t *testing.T) {
	rec := &slotRecorder{}
	b := &Batcher{m: &Model{ReusePrefix: true}, gpu: rec, slots: []cacheSlot{
		{prefix: []int{1, 2}, stamp: 2, s: &session{}},
		{prefix: []int{1}, stamp: 1, s: &session{}},
		{prefix: []int{1, 2, 3}, stamp: 3, s: &session{}, job: &request{}},
	}}
	if i, n := b.choose([]int{1, 2, 3, 4}); i != 0 || n != 2 {
		t.Fatal("longest idle prefix", i, n)
	}
	if i, n := b.choose([]int{1, 2}); i != 1 || n != 1 {
		t.Fatal("need a new token", i, n)
	}
	ctx, cancel := context.WithCancel(context.Background())
	j := &request{ctx: ctx, prompt: []int{7}, pieces: make(chan string)}
	b.admit(j)
	if len(rec.released) != 1 || rec.released[0] != 1 || b.slots[1].job != j {
		t.Fatal("wrong LRU eviction", rec.released)
	}
	cancel()
	b.finish(1, nil)
	if !errors.Is(j.err, context.Canceled) || b.slots[1].s != nil || len(rec.released) != 2 {
		t.Fatal("retained cancelled state")
	}
	b.m.ReusePrefix = false
	j = &request{ctx: context.Background(), prompt: []int{9}, pieces: make(chan string)}
	b.admit(j)
	b.finish(1, nil)
	if b.slots[1].s != nil || len(rec.released) != 3 {
		t.Fatal("retained disabled cache")
	}
}
