//go:build hip && linux && amd64

package qwen4

import (
	"cmp"
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// 记录同步调用的墙钟耗时，包括传输和等待，不代表纯内核时间。
type profileGPU struct {
	Accelerator
	costs map[string]time.Duration
	calls map[string]int
}

func (g *profileGPU) add(label string, start time.Time) {
	g.costs[label] += time.Since(start)
	g.calls[label]++
}

func (g *profileGPU) Greedy(w compute.PackedMatrix, x []float32) (int, error) {
	defer g.add("output + argmax", time.Now())
	return g.Accelerator.Greedy(w, x)
}

func (g *profileGPU) Dense(w compute.PackedMatrix, x, y []float32) error {
	defer g.add(fmt.Sprintf("GEMM kind=%d %dx%d batch=%d", w.Kind, w.Rows, w.Cols, len(x)/w.Cols), time.Now())
	return g.Accelerator.Dense(w, x, y)
}

func (g *profileGPU) Mul(w []byte, kind, cols, rows int, ids []int, x, y []float32) error {
	label := fmt.Sprintf("matvec kind=%d %dx%d", kind, rows, cols)
	defer g.add(label, time.Now())
	return g.Accelerator.Mul(w, kind, cols, rows, ids, x, y)
}

func (g *profileGPU) MixStreams(down, up, router compute.PackedMatrix, x, out []float32, state *compute.ResidualBatch) error {
	defer g.add("residual mix", time.Now())
	return g.Accelerator.MixStreams(down, up, router, x, out, state)
}

func (g *profileGPU) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	defer g.add("experts", time.Now())
	return g.Accelerator.Experts(w, ids, weights, x, y)
}

func (g *profileGPU) Recurrent(layer int, reset bool, w compute.RecurrentWeights, x, ab, out []float32) error {
	defer g.add("recurrent", time.Now())
	return g.Accelerator.Recurrent(layer, reset, w, x, ab, out)
}

func (g *profileGPU) Delta(layer int, reset bool, x, y []float32) error {
	defer g.add("delta", time.Now())
	return g.Accelerator.Delta(layer, reset, x, y)
}

func TestProfileGPU(t *testing.T) {
	if os.Getenv("PERCH_PROFILE") != "1" || os.Getenv("PERCH_QWEN4_DIR") == "" {
		t.Skip("enable with PERCH_PROFILE=1 and PERCH_QWEN4_DIR")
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
	if err = p.CacheExperts(4096 << 20); err != nil {
		t.Fatal(err)
	}
	if err = m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	id, err := m.Prompt("Hello")
	if err != nil {
		t.Fatal(err)
	}
	const n = 16
	ref, err := m.Run(id, n)
	if err != nil {
		t.Fatal(err)
	}
	for _, path := range []struct {
		name                               string
		generic, split, splitDelta, mapped bool
	}{
		{"generic", true, true, true, false},
		{"specialized", false, true, true, false},
		{"gpu-mix", false, false, true, false},
		{"mapped", false, false, true, true},
		{"recurrent", false, false, false, true},
		{"argmax", false, false, false, true},
	} {
		if err := p.SetMapped(path.mapped); err != nil {
			t.Fatal(err)
		}
		m.ReadLogits = path.name != "argmax"
		m.SplitDelta = path.splitDelta
		p.Generic, m.SplitMix = path.generic, path.split
		t.Logf("profile %s (Hello, 16 tokens, 4096 MiB)", path.name)
		profileRun(t, m, p, ref, id)
	}
}

func profileRun(t *testing.T, m *Model, p *hip.Packed, ref Result, id int) {
	n := len(ref.IDs)
	g := &profileGPU{p, map[string]time.Duration{}, map[string]int{}}
	m.gpu = g
	hits, requests := p.Hits, p.Requests
	r, err := m.Run(id, n)
	if err != nil {
		t.Fatal(err)
	}
	if n != 16 || !slices.Equal(ref.IDs, r.IDs) {
		t.Fatal("output changed")
	}
	total := r.First + r.Decode
	rest := total
	var labels []string
	for label, d := range g.costs {
		rest -= d
		labels = append(labels, label)
	}
	slices.SortFunc(labels, func(a, b string) int { return cmp.Compare(g.costs[b], g.costs[a]) })
	t.Logf("total %.3f ms/token, expert hits %d/%d", float64(total)/1e6/float64(n), p.Hits-hits, p.Requests-requests)
	for _, label := range labels {
		t.Logf("%7.3f ms/token %3d calls/token %s", float64(g.costs[label])/1e6/float64(n), g.calls[label]/n, label)
	}
	t.Logf("%7.3f ms/token outside accelerator", float64(rest)/1e6/float64(n))
}

func (g *profileGPU) Attention(b compute.AttentionBatch, x, out []float32) (bool, error) {
	start := time.Now()
	ok, err := g.Accelerator.Attention(b, x, out)
	if ok {
		g.add("attention", start)
	}
	return ok, err
}
