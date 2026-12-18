//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"os"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/model/qwen4"
)

// 只记录一次真实预填充的任务表和半精度输入。权重地址在模型关闭前有效。
type gateCapture struct {
	*Packed
	layers []gateSnapshot
}

type gateSnapshot struct {
	kind         int
	table, input []float32 // 原始字节，按 hipMemcpy 的 Go 签名传递
}

func (g *gateCapture) Experts(w compute.ExpertWeights, ids []int, weights, x, y []float32) error {
	before := g.DevicePairCalls
	if err := g.Packed.Experts(w, ids, weights, x, y); err != nil {
		return err
	}
	if g.DevicePairCalls != before+1 {
		return fmt.Errorf("device expert path unavailable")
	}
	s := gateSnapshot{kind: w.Routed.Gate.Kind, table: make([]float32, tableBytes/4), input: make([]float32, len(y)/2)}
	if err := g.check("capture table", g.download(&s.table[0], g.scratch+pairTableOffset-4, tableBytes, deviceToHost)); err != nil {
		return err
	}
	if err := g.check("capture input", g.download(&s.input[0], g.halfWorkspace, uintptr(len(y)*2), deviceToHost)); err != nil {
		return err
	}
	g.layers = append(g.layers, s)
	return nil
}

func TestReplayPairs(t *testing.T) {
	prompt := os.Getenv("PERCH_PAIR_PROMPT")
	if prompt == "" {
		t.Skip("run scripts/profile-pair --replay")
	}
	m, err := qwen4.Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.gate128[0] == 0 {
		t.Fatal("missing gate128 kernels")
	}
	p.WMMA, p.DotExperts, p.MMQ, p.HalfDown = true, true, true, true
	p.lastRoutes = 0 // 回放完整的 40 层任务表。
	m.DeviceDecode = true
	g := &gateCapture{Packed: p}
	if err := m.Prepare(g); err != nil {
		t.Fatal(err)
	}
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), 256); err != nil || !ok {
		t.Fatalf("preload %t %v", ok, err)
	}
	ids, err := m.Encode(prompt)
	if err != nil || len(ids) != 256 {
		t.Fatalf("expected 256 tokens: %v", err)
	}
	if _, err := m.RunIDs(ids, 1); err != nil {
		t.Fatal(err)
	}
	if len(g.layers) != 40 {
		t.Fatalf("captured %d layers", len(g.layers))
	}
	// 推理已经结束，借用临时区回放。每层前 1 MiB 放输入，随后是对齐的表。
	const stride = 2 << 20
	// 表前 4 字节存块数，描述符按 16 字节对齐。
	const tableOffset = (1 << 20) + 16
	const tiles = 256 + 256*8/pairRows
	for i, s := range g.layers {
		base := p.scratch + uintptr(i*stride)
		if err := p.check("replay input", p.upload(base, &s.input[0], uintptr(len(s.input)*4), hostToDevice)); err != nil {
			t.Fatal(err)
		}
		if err := p.check("replay table", p.upload(base+tableOffset-4, &s.table[0], tableBytes, hostToDevice)); err != nil {
			t.Fatal(err)
		}
	}
	run := func(i int, wide bool) {
		base := p.scratch + uintptr(i*stride)
		p.DisableGate128 = !wide
		if err := p.launchPairGate(base+tableOffset, tiles, g.layers[i].kind, base, p.y); err != nil {
			t.Fatal(err)
		}
	}
	// 两个 FP16 值合在一个字里，按位比较所有槽和输出行。
	ref, got := make([]float32, 256*8*512/2), make([]float32, 256*8*512/2)
	for i := range g.layers {
		for j, out := range [][]float32{ref, got} {
			// 先写入两组不同的位模式，避免漏写时两条路径读到同一份旧输出。
			for k := range out {
				out[k] = math.Float32frombits(uint32(j+1) * 0x7c007c00)
			}
			if err := p.check("initialize replay result", p.upload(p.y, &out[0], uintptr(len(out)*4), hostToDevice)); err != nil {
				t.Fatal(err)
			}
			run(i, j == 1)
			if err := p.check("replay result", p.download(&out[0], p.y, uintptr(len(out)*4), deviceToHost)); err != nil {
				t.Fatal(err)
			}
		}
		for k, v := range ref {
			if math.Float32bits(v) != math.Float32bits(got[k]) {
				t.Fatalf("layer %d word %d differs", i, k)
			}
		}
	}
	for round := 0; round <= 7; round++ {
		for _, variant := range []int{round % 2, 1 - round%2} {
			start := time.Now()
			for i := range g.layers {
				run(i, variant == 1)
			}
			if err := p.check("replay sync", p.mapped.sync(0)); err != nil {
				t.Fatal(err)
			}
			if round != 0 {
				fmt.Printf("REPLAY,%d,%d,%.3f\n", variant, round, float64(time.Since(start))/1e6)
			}
		}
	}
}
