//go:build hip && linux && amd64

package qwen4

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
)

func TestBatchGPU(t *testing.T) {
	m := openMTP(t)
	m.MTP = false
	m.ReusePrefix = true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	const n = 24
	var prompts [][]int
	var refs []Result
	for _, q := range []string{"Count from 1 to 30, separated by commas.", "用三句话介绍西湖。", "Write a Python function to reverse a linked list.", "List the months of the year in French.", "Explain photosynthesis.", "请简要介绍长江。", "Write a short poem about clouds.", "What are prime numbers?"} {
		ids, err := m.ChatIDs([]Message{{"user", q}})
		if err != nil {
			t.Fatal(err)
		}
		prompts = append(prompts, ids)
		r, err := m.RunIDs(ids, n)
		if err != nil {
			t.Fatal(err)
		}
		refs = append(refs, r)
	}
	long := slices.Repeat(prompts[0], 2100/len(prompts[0])+1)
	longRef, err := m.RunIDs(long, 6)
	if err != nil {
		t.Fatal(err)
	}
	m.ClearPrefix()
	b := &Batcher{m: m, gpu: m.gpu.(sequenceDevice), slots: make([]cacheSlot, 8)}
	job := func(ids []int, count int) *request {
		return &request{ctx: context.Background(), prompt: slices.Clone(ids), limit: count, pieces: make(chan string, count), start: time.Now()}
	}
	check := func(j *request, k int) {
		if j.err != nil || !slices.Equal(j.result.IDs, refs[k].IDs[:min(len(refs[k].IDs), j.limit)]) {
			t.Fatalf("case %d: %v got %v want %v", k, j.err, j.result.IDs, refs[k].IDs)
		}
	}
	for run := 1; run <= 3; run++ {
		sizes := []int{1, 2, 4, 8}
		if run%2 == 0 {
			slices.Reverse(sizes)
		}
		for _, size := range sizes {
			jobs := make([]*request, size)
			for i := range jobs {
				jobs[i] = job(prompts[i], n)
				b.admit(jobs[i])
			}
			b.tick()
			start := time.Now()
			for range n - 1 {
				b.tick()
			}
			elapsed := time.Since(start)
			total := 0
			for _, j := range jobs {
				total += len(j.result.IDs) - 1
			}
			fmt.Printf("BATCH,%d,%d,%d,%.2f,%.2f\n", run, size, total, elapsed.Seconds()*1000, float64(total)/elapsed.Seconds())
			for i, j := range jobs {
				check(j, i)
			}
		}
	}
	for i := range 2 {
		j := job(append(slices.Clone(prompts[i]), refs[i].IDs...), 2)
		b.admit(j)
		if j.result.Cached != len(prompts[i])+n-1 {
			t.Fatal("cache", i, j.result.Cached)
		}
		b.tick()
		b.tick()
		if j.err != nil {
			t.Fatal(j.err)
		}
	}

	// 让长输入先跨过 2K，途中插入短请求，取消其中一个再补入新请求。
	a := job(long, 6)
	b.admit(a)
	for range (len(long) - 1) / compute.MaxPrefillBatch {
		b.tick()
	}
	c := job(prompts[2], 10)
	d := job(prompts[4], 10)
	ctx, cancel := context.WithCancel(context.Background())
	d.ctx = ctx
	b.admit(c)
	b.admit(d)
	b.tick()
	b.tick()
	cancel()
	b.tick()
	if !errors.Is(d.err, context.Canceled) {
		t.Fatalf("cancel: %v", d.err)
	}
	e := job(prompts[1], 5)
	b.admit(e)
	for range 7 {
		b.tick()
	}
	if a.err != nil || !slices.Equal(a.result.IDs, longRef.IDs) {
		t.Fatalf("long: %v got %v want %v", a.err, a.result.IDs, longRef.IDs)
	}
	check(c, 2)
	check(e, 1)
	fmt.Printf("INTERLEAVE,long=%d,cancel=ok,rejoin=ok\n", len(long))
}
