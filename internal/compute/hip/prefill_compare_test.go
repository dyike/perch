//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

// 比较同一个进程、同一份常驻权重的两条 Prefill 路径。每次都重算整个前缀。
func TestPrefillComparison(t *testing.T) {
	if os.Getenv("PERCH_PREFILL_COMPARE") != "1" {
		t.Skip("run scripts/test-prefill")
	}
	m, err := qwen4.Open(os.Getenv("PERCH_QWEN4_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	profile := os.Getenv("PERCH_PROFILE_KERNELS") == "1"
	batchOnly := os.Getenv("PERCH_COMPARE_BATCH") == "1"
	kernelsOnly := os.Getenv("PERCH_COMPARE_WMMA") == "1"
	factorsOnly := os.Getenv("PERCH_COMPARE_FACTORS") == "1"
	halfOnly := os.Getenv("PERCH_COMPARE_HALF") == "1"
	var old *Packed
	if !halfOnly && !batchOnly && !kernelsOnly && !profile {
		old, err = OpenPacked(os.Getenv("PERCH_BASE_KERNEL"))
		if err != nil {
			t.Fatal(err)
		}
		defer old.Close()
		if old.deviceDown[0] == 0 || old.deviceDown[1] == 0 {
			t.Fatal("missing baseline Down kernels")
		}
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashPrefill == 0 || p.bf16Block == 0 || p.pairedHeads == 0 || p.group4 == 0 || p.compactPairs == 0 || p.prefillRoutes == 0 {
		t.Fatal("rebuild prefill kernels")
	}
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	m.DeviceDecode, m.ReusePrefix = true, true
	if err = m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if err = m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	if _, err = p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), 256); err != nil || !ok {
		t.Fatalf("preload %t %v", ok, err)
	}
	// 只交换此次修改涉及的内核入口，模型、工作区、缓存容量均不变。
	current := 1
	selectPath := func(path int) {
		if current == path {
			return
		}
		p.residualFactors, old.residualFactors = old.residualFactors, p.residualFactors
		p.hcFactors, old.hcFactors = old.hcFactors, p.hcFactors
		if factorsOnly {
			p.residualWide, old.residualWide = old.residualWide, p.residualWide
			p.wmmaHCMix, old.wmmaHCMix = old.wmmaHCMix, p.wmmaHCMix
			current = path
			return
		}
		p.flashPrefill, old.flashPrefill = old.flashPrefill, p.flashPrefill
		p.bf16Block, old.bf16Block = old.bf16Block, p.bf16Block
		p.lastRoutes, old.lastRoutes = old.lastRoutes, p.lastRoutes
		p.group4, old.group4 = old.group4, p.group4
		p.tileMM, old.tileMM = old.tileMM, p.tileMM
		p.wmmaHCMix, old.wmmaHCMix = old.wmmaHCMix, p.wmmaHCMix
		p.w8a8, old.w8a8 = old.w8a8, p.w8a8
		p.deviceDown, old.deviceDown = old.deviceDown, p.deviceDown
		p.causalHeads, old.causalHeads = old.causalHeads, p.causalHeads
		p.sparseHeads, old.sparseHeads = old.sparseHeads, p.sparseHeads
		p.DisablePairedHeads = path == 0
		p.DisableAsyncAttention = path == 0
		current = path
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal("expected 256 tokens", len(base), err)
	}
	ids := slices.Repeat(base, 16)
	aligned := os.Getenv("PERCH_GUFO_ALIGNED") == "1"
	if profile {
		if aligned {
			if err := p.EnableGufoPrefill(); err != nil {
				t.Fatal(err)
			}
		}
		if !p.GufoPrefill {
			m.PrefillBatch = 1024
		}
		profilePrefill(t, p, m, ids)
		return
	}

	sizes := []int{64, 128, 256, 4096}

	flash, bf := p.flashPrefill, p.bf16Block
	if halfOnly {
		if p.mixHalf == 0 {
			t.Fatal("missing FP16 expert kernels")
		}
		sizes = []int{128, 256, 512, 1024, 4096}
	} else if factorsOnly {
		if p.residualFactors == 0 || p.hcFactors == 0 || old.residualWide == 0 || old.wmmaHCMix == 0 {
			t.Fatal("missing residual comparison kernels")
		}
		sizes = []int{128, 256, 512, 1024, 4096}
	} else if kernelsOnly {
		sizes = []int{256, 512, 1024, 2048, 4096}
	} else if batchOnly {
		sizes = []int{512, 1024, 2048, 4096}
	}
	for _, n := range sizes {
		rounds := 7
		if n > 256 && !factorsOnly && !halfOnly {
			rounds = 3
		}
		var ref [2]qwen4.Result
		for run := 0; run <= rounds; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				if halfOnly {
					p.HalfOutput = path == 1 && !aligned
					p.GufoPrefill = false
					if aligned && path == 1 {
						if err := p.EnableGufoPrefill(); err != nil {
							t.Fatal(err)
						}
					}
				} else if kernelsOnly {
					p.flashPrefill, p.bf16Block = flash, bf
					if path == 0 {
						p.flashPrefill, p.bf16Block = 0, 0
					}
				} else if !batchOnly {
					selectPath(path)
				}
				m.PrefillBatch = 1024
				if p.GufoPrefill {
					m.PrefillBatch = 4096
				}
				if path == 0 && !kernelsOnly && !factorsOnly && !halfOnly {
					m.PrefillBatch = 256
					if batchOnly {
						m.PrefillBatch = 512
					}
				}
				m.ClearPrefix()
				count := 1
				if run == 0 {
					count = 8
				}
				before := p.MappedSyncs
				r, err := m.RunIDs(ids[:n], count)
				if err != nil || r.Cached != 0 || len(r.IDs) != count {
					t.Fatal(n, r.IDs, err)
				}
				if run == 0 {
					ref[path] = r
					if path == 1 && halfOnly {
						fmt.Printf("HALF,%d,%t,%v,%v\n", n, slices.Equal(ref[0].IDs, r.IDs), ref[0].IDs, r.IDs)
					}
				}
				// 半精度改变舍入。记录两条路径的差异，分别检查每条路径的确定性。
				want := ref[0]
				if halfOnly {
					want = ref[path]
				}
				if !slices.Equal(want.IDs[:count], r.IDs) {
					t.Fatal("prefill mismatch", n, want.IDs, r.IDs)
				}
				if run > 0 {
					fmt.Printf("PREFILL,%d,%d,%d,%.3f,%.2f,%d,%d\n", n, path, run, r.Prefill.Seconds()*1e3, float64(n)/r.Prefill.Seconds(), r.IDs[0], p.MappedSyncs-before)
				}
			}
		}
	}
}
