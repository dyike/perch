//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

// 首次选词后更换计数器，保留同一次 RunIDs 的历史与专家缓存。
type phaseProbe struct {
	*profileGPU
	device                *hip.Packed
	first                 *profileGPU
	pre                   hip.TransferTiming
	bytes, hits, requests uint64
}

func newCounters(p *hip.Packed) *profileGPU {
	p.Timing = &hip.TransferTiming{}
	return &profileGPU{p, map[string]time.Duration{}, map[string]int{}}
}

func (g *phaseProbe) Greedy(w compute.PackedMatrix, x []float32) (int, error) {
	id, err := g.profileGPU.Greedy(w, x)
	if g.first == nil {
		p := g.device
		g.first, g.pre = g.profileGPU, *p.Timing
		g.bytes, g.hits, g.requests = p.Uploaded, p.Hits, p.Requests
		g.profileGPU = newCounters(p)
	}
	return id, err
}

func (g *profileGPU) row(path, phase string, run, n int, total time.Duration, tr hip.TransferTiming, bytes, hits, requests uint64) string {
	d := map[string]time.Duration{}
	other := total
	for k, v := range g.costs {
		other -= v
		switch {
		case k == "attention", strings.HasPrefix(k, "matvec "), strings.HasPrefix(k, "GEMM "):
			k = "projection"
		}
		d[k] += v
	}
	ms := func(v time.Duration) float64 { return float64(v) / 1e6 }
	return fmt.Sprintf("%s,%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%.3f,%d,%.3f,%d,%d", path, phase, run, n, ms(total), ms(d["experts"]), ms(d["recurrent"]), ms(d["residual mix"]), ms(d["projection"]), ms(d["output + argmax"]), ms(other), ms(tr.ExpertCopy), tr.Copies, ms(tr.Wait), tr.Syncs, float64(bytes)/(1<<20), hits, requests)
}

// 只在预热时记录各层的选择分布，避免输出 CSV 的时间混入计时轮。
type routeProbe struct {
	Accelerator
	layer int
}

func (g *routeProbe) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	var counts [256]int
	for _, id := range ids {
		counts[id]++
	}
	var distinct, hot, peak, gate, down, groups int
	for id, c := range counts {
		if c == 0 {
			continue
		}
		distinct++
		if c >= 16 {
			hot += c
		}
		if c > counts[peak] {
			peak = id
		}
		// 第 34 步的两种分组方式与当前统一的八槽分组。
		gate += (c + 3) / 4
		down += c/8 + (c%8+3)/4
		groups += (c + 7) / 8
	}
	fmt.Printf("ROUTE,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", len(ids)/8, g.layer, distinct, len(ids), hot, peak, counts[peak], gate, down, groups)
	g.layer++
	return g.Accelerator.Experts(w, ids, weights, x, y)
}

func TestProfileStages(t *testing.T) {
	if os.Getenv("PERCH_STAGE_PROFILE") != "1" {
		t.Skip("use scripts/profile-stages")
	}
	m, err := Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ids, err := m.Encode(os.Getenv("PERCH_STAGE_PROMPT"))
	if err != nil {
		t.Fatal(err)
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := p.Close(); err != nil {
			t.Error(err)
		}
	}()
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err = m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if os.Getenv("PERCH_STAGE_MIXED") == "1" {
		if err = m.PrepareMixed(); err != nil {
			t.Fatal(err)
		}
	}
	if v := os.Getenv("PERCH_MMQ"); v != "" {
		p.MMQ, err = strconv.ParseBool(v)
		if err != nil {
			t.Fatal(err)
		}
	}
	p.HalfDown = os.Getenv("PERCH_HALF_DOWN") == "1"
	p.PairExperts = p.HalfDown || os.Getenv("PERCH_PAIR") == "1"
	p.WMMA = os.Getenv("PERCH_WMMA") == "1"
	n := 16
	var ref []int
	fmt.Println("STAGE,path,phase,run,positions,total_ms,experts_ms,recurrent_ms,mix_ms,projection_ms,output_ms,other_ms,copy_ms,copies,wait_ms,syncs,uploaded_mib,hits,requests")
	paths := []string{"uncached", "uncached-mapped", "cached", "cached-mapped", "cached-step"}
	mode := os.Getenv("PERCH_PROFILE_EXPERTS")
	switch mode {
	case "dot", "tiles", "projections":
		paths = []string{"float", "dot"}
		if mode == "projections" {
			paths = []string{"dot"}
			if p.MMQ {
				paths = []string{"mmq"}
			}
			if p.PairExperts {
				paths = []string{"pair"}
				if p.HalfDown {
					paths = []string{"half-down"}
				}
			}
			p.DotExperts = true
			fmt.Println("MOE,positions,run,gate_ms,up_ms,activation_ms,down_ms,shared_mix_ms,distinct_experts,slots,groups_per_projection,slots_in_experts_with_16_or_more,mmq_slots_all_projections,pair_slots,pair_padded,half_down_slots")
		}
		if mode == "tiles" {
			paths = []string{"untiled", "tiled"}
			p.DotExperts = true
		}
		if mode != "tiles" && os.Getenv("Q8_TILES") != "false" {
			if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
				t.Fatal(err)
			}
		}
		n = 1
		p.WMMA = true
		_, eager, err := p.PrepareExperts(m.RoutedMatrices(), RoutedExpertCount)
		if err != nil {
			t.Fatal(err)
		}
		if !eager && (p.PairExperts || os.Getenv("REQUIRE_EAGER") == "true") {
			t.Fatal("expert preload required")
		}
		t.Logf("expert preload=%t", eager)
	case "parallel":
		paths = []string{"uncached", "uncached-parallel", "cached", "cached-parallel"}
	case "router":
		paths = []string{"cached", "cached-split-router", "registered", "registered-split-router"}
	case "":
	default:
		t.Fatal("PERCH_PROFILE_EXPERTS must be projections, tiles, dot, parallel or router")
	}
	for _, path := range paths {
		if path == "tiled" {
			if size, err := p.PrepareTiles(m.DenseQ8()); err != nil || size == 0 {
				t.Fatalf("Q8 tiles unavailable: %v", err)
			}
		}
		if mode == "dot" {
			p.DotExperts = path == "dot"
			ref = nil
		}
		if path == "registered" {
			if err = p.RegisterExperts(2048 << 20); err != nil {
				t.Fatal(err)
			}
		}
		m.SplitRouter = strings.HasSuffix(path, "-split-router") || mode == "parallel"
		if path == "cached" {
			if err = p.CacheExperts(4096 << 20); err != nil {
				t.Fatal(err)
			}
		}
		p.ParallelCopies = strings.HasSuffix(path, "-parallel")
		if err = p.SetMappedExperts(p.ParallelCopies || strings.HasSuffix(path, "-mapped")); err != nil {
			t.Fatal(err)
		}
		p.SerialState = path == "cached-step"
		m.gpu = p
		if mode == "projections" {
			fmt.Println("ROUTE,positions,layer,distinct,slots,slots_in_experts_with_16_or_more,most_selected_id,max_slots,old_gate_groups,old_down_groups,new_groups")
			m.gpu = &routeProbe{Accelerator: p}
		}
		warm, err := m.RunIDs(ids, n)
		if err != nil {
			t.Fatal(err)
		}
		if ref == nil {
			ref = warm.IDs
		}
		if len(ref) != n || !slices.Equal(ref, warm.IDs) {
			t.Fatal("warmup output changed or stopped early")
		}
		t.Logf("%s input=%d output IDs=%v", path, len(ids), ref)
		for run := 1; run <= 3; run++ {
			if mode == "projections" {
				p.Projections = &hip.ProjectionTiming{}
			}
			probe := &phaseProbe{profileGPU: newCounters(p), device: p}
			m.gpu = probe
			bytes, hits, requests := p.Uploaded, p.Hits, p.Requests
			r, err := m.RunIDs(ids, n)
			if err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(r.IDs, ref) {
				t.Fatal("profile changed output")
			}
			fmt.Println("STAGE," + probe.first.row(path, "prefill", run, len(ids), r.Prefill, probe.pre, probe.bytes-bytes, probe.hits-hits, probe.requests-requests))
			if n > 1 {
				fmt.Println("STAGE," + probe.row(path, "decode", run, n-1, r.Decode, *p.Timing, p.Uploaded-probe.bytes, p.Hits-probe.hits, p.Requests-probe.requests))
			}
			if t := p.Projections; t != nil {
				ms := func(d time.Duration) float64 { return float64(d) / 1e6 }
				fmt.Printf("MOE,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%d,%d,%d,%d,%d\n", len(ids), run, ms(t.Gate), ms(t.Up), ms(t.Activation), ms(t.Down), ms(t.Shared), t.Distinct, t.Slots, t.Groups, t.HotSlots, t.MMQSlots, t.PairSlots, t.PairPadded, t.HalfSlots)
				p.Projections = nil
			}
			p.Timing = nil
		}
	}
}
