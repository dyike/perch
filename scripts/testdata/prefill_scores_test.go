//go:build hip && linux && amd64

package qwen4

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 由 scripts/compare-prefill-scores 注入两个版本，逐位比较各自的完整词表输出。
func TestRevisionScores(t *testing.T) {
	revisionScores(t, []int{17, 65, 128, 255, 256}, nil)
}

func revisionScores(t *testing.T, sizes []int, setup func(*Model) error) {
	t.Helper()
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
	if err = p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err = m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if size, err := p.PrepareTiles(m.DenseQ8()); err != nil || size == 0 {
		t.Fatalf("Q8 tiles: %d %v", size, err)
	}
	if _, ok, err := p.PrepareExperts(m.RoutedMatrices(), RoutedExpertCount); err != nil || !ok {
		t.Fatalf("expert preload: %t %v", ok, err)
	}
	p.WMMA, p.DotExperts = true, true
	ids, err := m.Encode(os.Getenv("PERCH_SCORE_PROMPT"))
	if err != nil || len(ids) != 256 {
		t.Fatalf("prompt length %d: %v", len(ids), err)
	}
	if setup != nil {
		if err := setup(m); err != nil {
			t.Fatal(err)
		}
	}
	ids = slices.Repeat(ids, (slices.Max(sizes)+len(ids)-1)/len(ids))
	for _, mode := range []string{"default", "combined"} {
		p.HalfDown = mode == "combined"
		p.MMQ, p.PairExperts = p.HalfDown, p.HalfDown
		if p.HalfDown && os.Getenv("PERCH_SCORE_GUFO") == "1" {
			// 仍允许短输入探针编译到尚无此配置的旧提交。
			config, ok := any(p).(interface{ EnableGufoPrefill() error })
			if !ok {
				t.Fatal("baseline does not support Gufo prefill")
			}
			if err := config.EnableGufoPrefill(); err != nil {
				t.Fatal(err)
			}
			mode = "gufo"
		}
		for _, n := range sizes {
			s := m.newSession()
			h := s.prefill(ids[:n])
			for step := range 2 {
				if s.err != nil {
					t.Fatal(s.err)
				}
				v := s.mat("output", h)
				if s.err != nil {
					t.Fatal(s.err)
				}
				best, err := bestToken(v)
				if err != nil {
					t.Fatal(err)
				}
				data := make([]byte, 4*len(v))
				for i, x := range v {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatal("non-finite logit")
					}
					binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(x))
				}
				fmt.Printf("SCORE,%s,%d,%d,%d,%d,%x\n", mode, n, step, best, len(v), sha256.Sum256(data))
				if step == 0 {
					h = s.hidden(best)
				}
			}
		}
	}
}
