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
	routerOnly := os.Getenv("PERCH_COMPARE_ROUTER") == "1"
	reuseOnly := os.Getenv("PERCH_COMPARE_INPUT_REUSE") == "1"
	tailsOnly := os.Getenv("PERCH_COMPARE_TAILS") == "1"
	localComparison := reuseOnly || routerOnly || tailsOnly
	expertsOnly := os.Getenv("PERCH_COMPARE_EXPERTS") == "1"
	factorsOnly := os.Getenv("PERCH_COMPARE_FACTORS") == "1"
	halfOnly := os.Getenv("PERCH_COMPARE_HALF") == "1"
	var old *Packed
	if !localComparison && !halfOnly && !batchOnly && !kernelsOnly && !profile {
		old, err = OpenPacked(os.Getenv("PERCH_BASE_KERNEL"))
		if err != nil {
			t.Fatal(err)
		}
		defer old.Close()
		if old.deviceDown[0] == 0 || old.deviceDown[1] == 0 {
			t.Fatal("missing baseline Down kernels")
		}
	}
	module := "../../../build/quant.hsaco"
	if os.Getenv("PERCH_PROFILE_SLOTS") == "1" {
		module = "../../../build/quant-slots.hsaco"
	}
	p, err := OpenPacked(module)
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	if p.flashPrefill == 0 || p.bf16Block == 0 || p.pairedHeads == 0 || p.group4 == 0 || p.compactPairs == 0 || p.prefillRoutes == 0 {
		t.Fatal("rebuild prefill kernels")
	}
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	m.DeviceDecode, m.ReusePrefix = true, true
	if os.Getenv("PERCH_COMPARE_GDN_LDS") == "1" || os.Getenv("PERCH_PROFILE_128K") == "1" || os.Getenv("PERCH_PROFILE_Z") == "1" || os.Getenv("PERCH_COMPARE_HOT") != "" {
		if err := p.EnableHalfKV(); err != nil {
			t.Fatal(err)
		}
		p.WideInt8 = os.Getenv("PERCH_WIDE_INT8") == "1"
		if os.Getenv("PERCH_PREFILL_ALIGNED") == "1" {
			if err := p.EnableNarrowProjections(); err != nil {
				t.Fatal(err)
			}
			if err := p.EnableGDNFMA(); err != nil {
				t.Fatal(err)
			}
		}
		if err := p.EnableGufoPrefill(); err != nil {
			t.Fatal(err)
		}
		m.PrefillBatch = 4096
		m.MTP, m.GufoMTP, m.Gufo043 = true, true, true
	}
	if os.Getenv("PERCH_PROFILE_VERIFY") == "1" || os.Getenv("PERCH_VERIFY_COMPARE") == "1" {
		m.MTP, m.GufoMTP, m.Gufo043 = true, true, true
	}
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
	// 先预留两条路径共用的流和缓存，避免专家全部驻留后再申请 GPU 内存。
	if os.Getenv("PERCH_COMPARE_4K") == "1" {
		if err := p.startSide(true, func() error { return nil }); err != nil {
			t.Fatal(err)
		}
		if err := p.joinSide(); err != nil {
			t.Fatal(err)
		}
		for i := 1; i < len(p.banks); i++ {
			if err := p.growBank(&p.banks[i], 0, 4096+16); err != nil {
				t.Fatal(err)
			}
		}
		if err := p.reserveIndexAngles(8192); err != nil {
			t.Fatal(err)
		}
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
		if expertsOnly {
			p.wideGate, old.wideGate = old.wideGate, p.wideGate
			p.wideDown, old.wideDown = old.wideDown, p.wideDown
			current = path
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
		p.bf16Block8, old.bf16Block8 = old.bf16Block8, p.bf16Block8
		p.router8, old.router8 = old.router8, p.router8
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
		p.SerialExperts = os.Getenv("PERCH_SERIAL_PROFILE") == "1"
		if aligned && !p.GufoPrefill {
			if err := p.EnableGufoPrefill(); err != nil {
				t.Fatal(err)
			}
		}
		if p.GufoPrefill {
			m.PrefillBatch = 4096
		} else {
			m.PrefillBatch = 1024
		}
		if os.Getenv("PERCH_COMPARE_4K") == "1" || os.Getenv("PERCH_COMPARE_INDEX") == "1" || os.Getenv("PERCH_COMPARE_NARROW") == "1" || os.Getenv("PERCH_COMPARE_QKV") == "1" || os.Getenv("PERCH_COMPARE_RECURRENT") == "1" {
			compareProjection(t, p, m, base)
			return
		}
		if os.Getenv("PERCH_VERIFY_COMPARE") == "1" {
			compareVerifyAttention(t, p, m, base)
			return
		}
		if os.Getenv("PERCH_REFERENCE_ATTENTION") == "1" {
			p.indexFour, p.verifyAttention = 0, 0
		}
		if os.Getenv("PERCH_REFERENCE_ATTENTION") == "1" || os.Getenv("PERCH_REFERENCE_KERNELS") == "1" {
			p.compactFlash, p.verifyQ8 = 0, [7]uintptr{}
		}
		profilePrefill(t, p, m, ids)
		return
	}

	sizes := []int{64, 128, 256, 4096}

	partial := p.w8a8Partial
	if tailsOnly && partial == 0 {
		t.Fatal("missing partial W8A8 projection")
	}
	router8, bf8 := p.router8, p.bf16Block8
	if routerOnly && (router8 == 0 || bf8 == 0) {
		t.Fatal("missing 8x8 projections")
	}
	flash, bf := p.flashPrefill, p.bf16Block
	if expertsOnly || localComparison {
		if err := p.EnableGufoPrefill(); err != nil {
			t.Fatal(err)
		}
		if reuseOnly && p.pairInputGate == 0 {
			t.Fatal("missing fused shared gate kernel")
		}
		for i := range p.wideGate {
			if (expertsOnly && (old.wideGate[i] == 0 || old.wideDown[i] == 0)) || p.wideGate[i] == 0 || p.wideDown[i] == 0 {
				t.Fatal("missing wide expert kernels")
			}
		}
		sizes = []int{128, 256, 512, 1024, 4096}
		if tailsOnly {
			sizes = []int{511, 513, 527, 528, 529, 1023, 1024, 1025}
		}
	} else if halfOnly {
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
		if n > 256 && !localComparison && !expertsOnly && !factorsOnly && !halfOnly {
			rounds = 3
		}
		var ref [2]qwen4.Result
		for run := 0; run <= rounds; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				if tailsOnly {
					p.w8a8Partial = partial
					if path == 0 {
						p.w8a8Partial = 0
					}
				} else if routerOnly {
					p.router8, p.bf16Block8 = router8, bf8
					if path == 0 {
						p.router8, p.bf16Block8 = 0, 0
					}
				} else if reuseOnly {
					p.disableInputReuse = path == 0
				} else if halfOnly {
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
				if path == 0 && !localComparison && !kernelsOnly && !expertsOnly && !factorsOnly && !halfOnly {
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

// 各场景先走普通贪心，再交替测量两条验证路径。每次清掉历史。
func compareVerifyAttention(t *testing.T, p *Packed, m *qwen4.Model, base []int) {
	split, four := p.verifyAttention, p.indexFour
	if split == 0 || four == 0 {
		t.Fatal("rebuild attention kernels")
	}
	kernels := os.Getenv("PERCH_COMPARE_KERNELS") == "1"
	flash, q8 := p.compactFlash, p.verifyQ8
	if kernels && (flash == 0 || slices.Contains(q8[:], uintptr(0))) {
		t.Fatal("missing compact attention or Q8")
	}
	choose := func(on bool) {
		p.verifyAttention, p.indexFour = split, four
		p.compactFlash, p.verifyQ8 = 0, [7]uintptr{}
		if kernels && on {
			p.compactFlash, p.verifyQ8 = flash, q8
		}
		if !kernels && !on {
			p.verifyAttention, p.indexFour = 0, 0
		}
	}
	ids := slices.Repeat(base, 64)
	cases := [][]int{base, ids[:4096], ids[:16376]}
	if kernels {
		copyIDs, err := m.ChatIDs([]qwen4.Message{{Role: "user", Content: "请逐字重复下面的英文句子，不要解释，只输出原句。\n" + m.Decode(base[:64])}})
		if err != nil || len(copyIDs) != 104 {
			t.Fatal(len(copyIDs), err)
		}
		cases = append([][]int{copyIDs}, cases...)
	}
	for _, prompt := range cases {
		n := len(prompt)
		count := 16
		if n == 16376 {
			count = 8
		} else if n == 104 {
			count = 64
		}
		choose(false)
		m.MTP = false
		m.ClearPrefix()
		ref, err := m.RunIDs(prompt, count)
		if err != nil || len(ref.IDs) != count {
			t.Fatal(n, ref.IDs, err)
		}
		m.MTP = true
		for run := 0; run <= 3; run++ {
			for _, path := range []int{run % 2, 1 - run%2} {
				choose(path == 1)
				m.ClearPrefix()
				r, err := m.RunIDs(prompt, count)
				if err != nil || r.Cached != 0 || r.VerifyBatches == 0 || !slices.Equal(r.IDs, ref.IDs) {
					t.Fatal(n, path, r.IDs, ref.IDs, err)
				}
				if run != 0 {
					fmt.Printf("VERIFY,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%d,%d,%d\n", n, path, run, r.Prefill.Seconds()*1000, r.VerifyTime.Seconds()*1000, r.Decode.Seconds()*1000, float64(count-1)/r.Decode.Seconds(), r.Accepted, r.Draft-r.Skipped, r.VerifyBatches)
				}
			}
		}
	}
}

// 保持模型常驻，仅切换待测的预填充内核。每组先预热两个路径。
func compareProjection(t *testing.T, p *Packed, m *qwen4.Model, base []int) {
	name := "QKV"
	wide, conv, head := p.wideQKV, p.convHeads, p.headW8A8
	recurrent := os.Getenv("PERCH_COMPARE_RECURRENT") == "1"
	narrow := os.Getenv("PERCH_COMPARE_NARROW") == "1"
	index := os.Getenv("PERCH_COMPARE_INDEX") == "1"
	focus := os.Getenv("PERCH_COMPARE_4K") == "1"
	gdn := os.Getenv("PERCH_COMPARE_GDN") == "1"
	compareLDS := os.Getenv("PERCH_COMPARE_GDN_LDS") == "1"
	lds := p.deltaLDS
	if compareLDS && (lds == 0 || p.deltaFMA2 == 0) {
		t.Fatal("rebuild GDN kernels")
	}
	flash := p.flash4096
	rounds := 3
	cached := p.indexCached
	sizes := []int{512, 1024, 4096, 8192, 16376}
	if focus {
		if flash == 0 {
			t.Fatal("rebuild 4K attention kernel")
		}
		sizes = []int{4096}
		name, rounds = "FOCUS", 7
		if gdn {
			if err := p.EnableGDNFMA(); err != nil {
				t.Fatal(err)
			}
		}
		if os.Getenv("PERCH_4K_NARROW") == "1" {
			if err := p.EnableNarrowProjections(); err != nil {
				t.Fatal(err)
			}
		}
	} else if index {
		name = "SPARSE"
		sizes = []int{4096, 8192, 16376}
		if cached == 0 || p.indexPair == 0 || p.indexFour == 0 {
			t.Fatal("rebuild index kernels")
		}
		if os.Getenv("PERCH_INDEX_NARROW") == "1" {
			if err := p.EnableNarrowProjections(); err != nil {
				t.Fatal(err)
			}
		}
	} else if narrow {
		name = "NARROW"
		if err := p.EnableNarrowProjections(); err != nil {
			t.Fatal(err)
		}
	} else if recurrent {
		name = "RECURRENT"
	}
	if !p.GufoPrefill || p.tiles.pool == 0 || (recurrent && (conv == 0 || head == 0)) || (name == "QKV" && (wide == 0 || p.group4 == 0)) {
		t.Fatal("rebuild projection kernels and enable Gufo prefill")
	}
	ids := slices.Repeat(base, 64)
	for _, n := range sizes {
		count := 1
		if n == 16376 {
			count = 8
		}
		var ref []int
		for run := 0; run <= rounds; run++ {
			// 预热核对输出，正式计时与 Gufo prefill-4096 一样只生成一个。
			if focus && run == 0 {
				count = 8
				if gdn {
					count = 16
				}
			}
			if focus && run == 1 {
				count = 1
				ref = ref[:1]
			}
			for _, path := range []int{run % 2, 1 - run%2} {
				p.wideQKV, p.convHeads, p.headW8A8 = wide, conv, head
				if focus && compareLDS {
					p.deltaLDS = lds
					if path == 0 {
						p.deltaLDS = 0
					}
				} else if focus && gdn {
					p.gdnFMA = path == 1
				} else if focus {
					p.flash4096 = flash
					if path == 0 {
						p.flash4096 = 0
					}
				} else if index {
					p.indexCached = cached
					if path == 0 {
						p.indexCached = 0
					}
				} else if narrow {
					p.narrowProjections = path == 1
				} else if path == 0 {
					if recurrent {
						p.convHeads, p.headW8A8 = 0, 0
					} else {
						p.wideQKV = 0
					}
				}
				m.ClearPrefix()
				r, err := m.RunIDs(ids[:n], count)
				if err != nil || r.Cached != 0 || len(r.IDs) != count {
					t.Fatal(n, path, r.IDs, err)
				}
				if gdn && run == 0 {
					// Gufo v0.43.0 的 requests.jsonl.gz 中，off/decode-4096 各轮文本相同。
					const gufo = "When the sun came up over the hills we could see the river from our house"
					if r.Text != gufo {
						t.Fatalf("GDN path=%d Gufo text mismatch: %q", path, r.Text)
					}
					t.Logf("GDN path=%d matches Gufo decode-4096: %q", path, r.Text)
				}
				if ref == nil {
					ref = r.IDs
				}
				if !slices.Equal(r.IDs, ref) {
					t.Fatal(name, "prediction changed", n, ref, r.IDs)
				}
				if run > 0 {
					fmt.Printf("%s,%d,%d,%d,%.3f,%d\n", name, n, path, run, r.Prefill.Seconds()*1000, r.IDs[0])
				}
			}
		}
	}
}
