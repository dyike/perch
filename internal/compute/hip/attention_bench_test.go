//go:build hip && linux && amd64

package hip

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"
	"time"
)

func TestAttentionProfile(t *testing.T) {
	if os.Getenv("PERCH_ATTN_PROFILE") != "1" {
		t.Skip("use scripts/profile-attention")
	}
	p, err := OpenPacked("../../../build/quant.hsaco")
	if err != nil {
		t.Fatal(err)
	}
	defer p.Close()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	if p.flashLong == 0 || p.flashPrefill == 0 || p.pairedHeads == 0 {
		t.Fatal("rebuild attention kernels")
	}
	rng := rand.New(rand.NewPCG(19, 78))
	x := make([]float32, maxTokens*8192+16384*1024)
	for i := range x {
		x[i] = 2*rng.Float32() - 1
	}
	check(p.writeInput(p.x, x))
	k := p.x + maxTokens*8192*4
	v := k + 16384*512*4
	list := v + 16384*512*4
	long := os.Getenv("PERCH_ATTN_LONG") == "1"
	pastSizes := []int{0, 193, 1920, 3072, 3073, 3584}
	if long {
		if p.compactFlash == 0 {
			t.Fatal("missing compact Flash Attention")
		}
		pastSizes = []int{4095, 4096, 8192, 12288, 12289, 16320}
	}
	for _, past := range pastSizes {
		sizes := []int{64, 128, 256, 512, maxTokens}
		switch past {
		case 0:
			sizes = append(sizes, 1023, 1025, 4095)
		case 193, 3073:
			sizes = []int{64, 78, 79}
		}
		if long {
			sizes = []int{512, maxTokens}
			switch past {
			case 4095, 16320:
				sizes = []int{64} // 最小查询批次，覆盖非对齐起点和 16K 上限。
			case 12289:
				sizes = []int{512}
			}
		}
		for _, n := range sizes {
			if !long && (past+n > 4096 || past == 3584 && n != 512) {
				continue
			}
			sel := uintptr(0)
			if n+past >= 2052 {
				sel = list
				a := make([]float32, n*513)
				// 每行只使用已完成的四词块，故意跳过前几块，覆盖起始分块全被屏蔽的情况。
				for i := range n {
					complete := (past + i + 1) / 4
					if complete <= 512 {
						continue
					}
					for j := range 512 {
						b := complete - 512 + j
						if past == 16320 {
							// 相邻两行的 512 个块完全不相交，外加尾块，覆盖 1025 个描述符的上限。
							b = j + 512*(i%2)
						} else if past >= 4096 && (past != 12289 || i%2 == 0) {
							// 奇数起点用远近交错的掩码，不能只检查两个查询中的一行。
							b = j * complete / 512
						} else if past == 3072 {
							b = (3*j + i%2) / 2
						}
						a[i*513+j] = math.Float32frombits(uint32(b))
					}
					a[i*513+512] = math.Float32frombits(uint32(complete))
				}
				check(p.writeInput(list, a))
			}
			var ref []float32
			for j := range 3 {
				p.mixed = j == 2
				p.DisablePairedHeads = j == 0
				run := func() { check(p.causalRows(p.x, k, v, p.y, n, n+past, sel)) }
				run()
				got := make([]float32, n*4096)
				check(p.readOutput(p.y, got))
				if j == 0 {
					ref = got
				} else if j == 2 {
					if n == 4096 && past == 0 {
						fused := p.flash4096
						if fused == 0 {
							t.Fatal("rebuild 4K attention kernel")
						}
						p.flash4096 = 0
						run()
						baseline := make([]float32, len(got))
						check(p.readOutput(p.y, baseline))
						p.flash4096 = fused
						if !slices.Equal(got, baseline) {
							t.Fatal("4K fused attention differs from separate gate")
						}
					}
					var diff, norm float64
					for i, v := range got {
						d := float64(v) - float64(ref[i])
						diff += d * d
						norm += float64(ref[i]) * float64(ref[i])
					}
					rel := math.Sqrt(diff / norm)
					if !(rel < 0.001) {
						t.Fatalf("past=%d n=%d relative error=%g", past, n, rel)
					}
					fmt.Printf("REL,%d,%d,%.8f\n", past, n, rel)
				} else if !slices.Equal(got, ref) {
					t.Fatal("different attention", j, n, past)
				}
				if j == 0 {
					continue
				}
				var times []float64
				for range 3 {
					start := time.Now()
					loops := 10
					if past >= 4096 {
						loops = 2
					}
					for range loops {
						run()
					}
					check(p.check("sync", p.mapped.sync(0)))
					times = append(times, time.Since(start).Seconds()*1000*10/float64(loops))
				}
				slices.Sort(times)
				fmt.Printf("ATTN,%d,%d,%d,%.3f\n", past, n, j-1, times[1])
			}
		}
	}
}
