//go:build hip && linux && amd64

package qwen4

import (
	"cmp"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
)

func TestFlashNextExperts(t *testing.T) {
	path := os.Getenv("PERCH_FLASH_NEXT_MTP")
	if path == "" {
		t.Skip("set PERCH_FLASH_NEXT_MTP")
	}
	w, err := OpenFlashNextMTP(path)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	checkFlashNextExperts(t, w.Experts, w.Router)
}

func TestFlashNextTrunkExperts(t *testing.T) {
	w := openTestFlashNext(t)
	layers := []int{0, 2, 4, 47}
	if os.Getenv("PERCH_FLASH_NEXT_ALL") == "1" {
		layers = make([]int, 48)
		for i := range layers {
			layers[i] = i
		}
	}
	for _, layer := range layers {
		t.Run(strconv.Itoa(layer), func(t *testing.T) {
			e, router, err := w.Experts(layer)
			if err != nil {
				t.Fatal(err)
			}
			checkFlashNextExperts(t, e, router)
		})
	}
}

func checkFlashNextExperts(t *testing.T, e compute.ExpertWeights, router compute.PackedMatrix) {
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	p, err := hip.OpenPacked("../../../build/quant.hsaco")
	check(err)
	defer p.Close()

	for _, f := range []compute.ExpertFFN{e.Shared, e.Routed} {
		for _, m := range []compute.PackedMatrix{f.Gate, f.Up, f.Down} {
			check(p.PreparePacked(m.Data))
		}
	}
	check(p.PreparePacked(e.SharedGate.Data))
	x := make([]float32, 2560)
	for i := range x {
		x[i] = float32((i*17+i/31)%97-48) / 32
	}
	ids := []int{511, 0, 257, 256, 34, 91, 313, 77, 456, 8}
	weights := []float32{.2, .18, .15, .12, .1, .08, .07, .05, .03, .02}
	ref := make([]float32, len(x))
	for slot, id := range append(slices.Clone(ids), 0) {
		f := e.Routed
		var scale float32
		if slot == len(ids) {
			f = e.Shared
			scale = 1 / (1 + float32(math.Exp(-float64(denseReference(e.SharedGate, x)[0]))))
		} else {
			scale = weights[slot]
		}
		mul := func(m compute.PackedMatrix, in []float32) []float32 {
			size := rowBytes(m.Kind, m.Cols) * m.Rows
			m.Data = m.Data[id*size : (id+1)*size]
			return denseReference(m, in)
		}
		g, u := mul(f.Gate, x), mul(f.Up, x)
		for i, v := range g {
			g[i] = v / (1 + float32(math.Exp(-float64(v)))) * u[i]
		}
		for i, v := range mul(f.Down, g) {
			ref[i] += scale * v
		}
	}
	got := make([]float32, len(x))
	bad := slices.Clone(ids)
	bad[0] = 512
	if err := p.FlashNextExperts(e, bad, weights, x, got); err == nil {
		t.Fatal("accepted expert 512")
	}
	for _, mapped := range []bool{false, true} {
		check(p.SetMapped(mapped))
		times := [2][]time.Duration{}
		for r := range 32 {
			for j := range 2 {
				k := (r + j) % 2
				p.SplitDecodeExperts = k == 0
				start := time.Now()
				check(p.FlashNextExperts(e, ids, weights, x, got))
				elapsed := time.Since(start)
				if r > 0 {
					times[k] = append(times[k], elapsed)
					continue
				}
				var diff, norm float64
				for i, v := range got {
					d := float64(v - ref[i])
					diff += d * d
					norm += float64(ref[i]) * float64(ref[i])
				}
				rel := math.Sqrt(diff / norm)
				t.Logf("variant=%d relative L2=%g", k, rel)
				if !(rel < 0.0001) {
					t.Fatal("expert output mismatch")
				}
			}
		}
		for i, v := range times {
			slices.Sort(v)
			t.Logf("mapped=%t generic=%t median=%v", mapped, i == 0, v[len(v)/2])
		}
	}

	check(p.PreparePacked(router.Data))
	for _, tie := range []bool{false, true} {
		if tie {
			router.Data = make([]byte, len(router.Data))
			check(p.PreparePacked(router.Data))
		}
		scores := denseReference(router, x)
		sorted := make([]int, len(scores))
		for j := range sorted {
			sorted[j] = j
		}
		slices.SortStableFunc(sorted, func(a, b int) int { return cmp.Compare(scores[b], scores[a]) })
		ids = sorted[:10]
		for i, id := range ids {
			weights[i] = scores[id]
		}
		softmax(weights)
		p.SplitDecodeExperts = false
		check(p.FlashNextExperts(e, ids, weights, x, ref))
		for _, mapped := range []bool{false, true} {
			check(p.SetMapped(mapped))
			check(p.FlashNextMoE(e, router, x, got))
			var diff, norm float64
			for i, v := range got {
				d := float64(v - ref[i])
				diff += d * d
				norm += float64(ref[i]) * float64(ref[i])
			}
			rel := math.Sqrt(diff / norm)
			t.Logf("router mapped=%t tie=%t relative L2=%g", mapped, tie, rel)
			if !(rel < 0.0001) {
				t.Fatal("routing mismatch")
			}
			if !tie && mapped {
				var times [2][]time.Duration
				for r := range 32 {
					for j := range 2 {
						k := (r + j) % 2
						p.SplitDecodeExperts = k == 0
						start := time.Now()
						check(p.FlashNextMoE(e, router, x, got))
						elapsed := time.Since(start)
						if r > 0 {
							times[k] = append(times[k], elapsed)
						}
					}
				}
				for i, v := range times {
					slices.Sort(v)
					t.Logf("MoE with router generic=%t median=%v", i == 0, v[len(v)/2])
				}
			}
		}
	}
}
