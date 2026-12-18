//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 固定 Gufo 预热文本的前缀。即使主干在第四个位置选择 You，仍可以检查第二个 no 后的标点。
func TestPrecision(t *testing.T) {
	m := openMTP(t)
	m.GufoMTP = true
	p := m.gpu.(*hip.Packed)
	prompt, err := m.Encode(os.Getenv("PERCH_BRIDGE"))
	if err != nil || len(prompt) != 64 {
		t.Fatal("run scripts/test-precision")
	}
	ids, err := m.Encode(` said, "No, no, no, you can't go that way.`)
	if err != nil || len(ids) != 16 {
		t.Fatal("unexpected fixture")
	}
	one, err := m.Encode(" one")
	if err != nil || len(one) != 1 {
		t.Fatal("unexpected one token")
	}
	prefix := draftPrefix(m.tensors["output.weight"], 98304)
	if err := p.PreparePacked(prefix.Data); err != nil {
		t.Fatal(err)
	}
	const short = hip.ProbeDense | hip.ProbeMix | hip.ProbeExperts
	for _, tc := range []struct {
		name string
		mode hip.ActivationProbe
	}{
		{"base", 0},
		{"head", hip.ProbeHead},
		{"dense", hip.ProbeDense},
		{"mix", hip.ProbeMix},
		{"experts", hip.ProbeExperts},
		{"wide", hip.ProbeWide},
		{"short", short},
		{"decode", short | hip.ProbeHead},
		{"all", short | hip.ProbeHead | hip.ProbeWide},
		{"q6_wide", 0},
		{"q4_small", 0},
		{"q4", 0},
		{"q4_head", hip.ProbeHead},
		{"q4_short", short},
		{"q4_decode", short | hip.ProbeHead},
		{"q4_all", short | hip.ProbeHead | hip.ProbeWide},
		{"int_head", hip.ProbeInteger | hip.ProbeHead},
		{"int_dense", hip.ProbeInteger | hip.ProbeDense},
		{"int_mix", hip.ProbeInteger | hip.ProbeMix},
		{"int_short", hip.ProbeInteger | short},
		{"int_decode", hip.ProbeInteger | short | hip.ProbeHead},
		{"q4_int_short", hip.ProbeInteger | short},
		{"q4_int_decode", hip.ProbeInteger | short | hip.ProbeHead},
		{"q4_int_all", hip.ProbeInteger | short | hip.ProbeHead | hip.ProbeWide},
		{"shape", hip.ProbeWide | hip.ProbeInteger | hip.ProbeShape},
		{"q4_shape_round", short | hip.ProbeWide | hip.ProbeShape},
		{"q4_shape_short", hip.ProbeInteger | short | hip.ProbeWide | hip.ProbeShape},
		{"q4_shape_decode", hip.ProbeInteger | short | hip.ProbeHead | hip.ProbeWide | hip.ProbeShape},
		{"reset", 0},
	} {
		p.Probe = tc.mode
		g := &headProbe{Packed: p}
		switch {
		case tc.name == "q6_wide":
			g.prefix = m.matrix("output")
			g.prefix.Rows = prefix.Rows
		case strings.HasPrefix(tc.name, "q4"):
			g.prefix = prefix
			if tc.name == "q4_small" {
				g.prefix.Rows = 32768
			}
		}
		m.gpu = g
		s := m.newSession()
		s.draft = &session{Model: m}
		s.prefill(prompt)
		if s.err != nil {
			t.Fatal(s.err)
		}
		var diff [4]float32
		var winner [4]int
		for i, id := range ids[:8] {
			d := s.draft
			guess, err := d.predict(s.rows[len(s.rows)-wide:], ids[i:i+1], false)
			if err != nil {
				t.Fatal(err)
			}
			if i == 0 || i == 7 {
				x, _ := d.mix("blk.40.nextn.hc_head", d.rows)
				var scores vector
				if g.prefix.Rows > 0 {
					scores = make(vector, g.prefix.Rows)
					if err := p.Dense(g.prefix, x, scores); err != nil {
						t.Fatal(err)
					}
				} else {
					scores = d.mat("output", x)[:32768]
				}
				if d.err != nil {
					t.Fatal(d.err)
				}
				k := 1 + i/7
				winner[k], err = bestToken(scores)
				if err != nil || winner[k] != guess {
					t.Fatalf("draft GPU=%d scores=%d err=%v", guess, winner[k], err)
				}
				other := 421
				if i == 7 {
					other = 13
				}
				diff[k] = scores[11] - scores[other]
			}
			x := s.hidden(id)
			if s.err != nil {
				t.Fatal(s.err)
			}
			if i == 2 || i == 3 {
				scores := s.mat("output", x)
				if s.err != nil {
					t.Fatal(s.err)
				}
				k := 0
				if i == 3 {
					k = 3
				}
				winner[k], err = bestToken(scores)
				if err != nil {
					t.Fatal(err)
				}
				if i == 2 {
					diff[0] = scores[2665] - scores[2523]
				} else {
					diff[3] = scores[11] - scores[one[0]]
				}
			}
		}
		path := -1
		switch tc.name {
		case "base":
			path = 0
		case "q4":
			path = 1
		}
		forced := replayDraft(t, m, g, prompt, ids, path)
		m.MTP = false
		ref, err := m.RunIDs(prompt, 16)
		if err != nil {
			t.Fatal(err)
		}
		m.MTP = true
		r, err := m.RunIDs(prompt, 16)
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(ref.IDs, r.IDs) {
			t.Errorf("%s greedy %v MTP %v", tc.name, ref.IDs, r.IDs)
		}
		fmt.Printf("PRECISION,%s,%d,%.6f,%d,%.6f,%d,%.6f,%d,%.6f,%d,%d,%d,%d,%q\n", tc.name, winner[0], diff[0], winner[1], diff[1], winner[2], diff[2], winner[3], diff[3], forced.Draft-forced.Skipped, forced.Accepted, r.Draft-r.Skipped, r.Accepted, r.Text)
	}
}

// 独立计时。真实生成期间没有 teacher，也不向模型传入参考续写。
func TestPrecisionLive(t *testing.T) {
	m := openMTP(t)
	p := m.gpu.(*hip.Packed)
	p.DisableInt8Tile = true // 保持第 56 步的四行基线。
	prompt, err := m.Encode(os.Getenv("PERCH_BRIDGE"))
	if err != nil || len(prompt) != 64 {
		t.Fatal("run scripts/test-precision --bench")
	}
	target, err := m.Encode(` said, "No, no, no, you can't go that way.`)
	if err != nil || len(target) != 16 {
		t.Fatal("unexpected fixture")
	}
	prefix := draftPrefix(m.tensors["output.weight"], 98304)
	if err := p.PreparePacked(prefix.Data); err != nil {
		t.Fatal(err)
	}
	const shape = hip.ProbeWide | hip.ProbeInteger | hip.ProbeShape
	const decode = shape | hip.ProbeHead | hip.ProbeMix | hip.ProbeDense | hip.ProbeExperts
	cases := []struct {
		name string
		mode hip.ActivationProbe
		rows int
		auto bool
	}{
		{"auto", 0, 0, true}, {"base", 0, 0, false}, {"shape", shape, 0, false},
		{"shape_q4_small", shape, 32768, false}, {"shape_q4", shape, 98304, false},
		{"shape_q4_decode", decode, 98304, false},
		{"four_q4_small", shape | hip.ProbeFour, 32768, false},
	}
	refs := map[hip.ActivationProbe][]int{}
	for run := 0; run <= 3; run++ {
		for i := range cases {
			c := cases[(i+run)%len(cases)]
			p.Probe = c.mode
			if refs[c.mode] == nil {
				m.gpu = p
				m.MTP = false
				m.GufoMTP = false
				ref, err := m.RunIDs(prompt, 16)
				if err != nil {
					t.Fatal(err)
				}
				if c.mode&hip.ProbeFour != 0 && !slices.Equal(ref.IDs, refs[shape]) {
					t.Fatal("four-row path changed greedy IDs")
				}
				refs[c.mode] = slices.Clone(ref.IDs)
			}
			m.gpu = p
			if c.rows != 0 {
				head := prefix
				head.Rows = c.rows
				m.gpu = &headProbe{Packed: p, prefix: head}
			}
			m.MTP = true
			m.GufoMTP = !c.auto
			got, err := m.RunIDs(prompt, 16)
			if err != nil || !slices.Equal(got.IDs, refs[c.mode]) {
				t.Fatalf("%s mismatch %v %v %v", c.name, err, got.IDs, refs[c.mode])
			}
			if run > 0 {
				fmt.Printf("MEASURE,%s,%d,%t,%.3f,%.3f,%d,%d,%d,%d\n", c.name, run, slices.Equal(got.IDs, target), got.First.Seconds()*1e3, float64(len(got.IDs)-1)/got.Decode.Seconds(), got.Draft-got.Skipped, got.Accepted, got.Restores, got.VerifyBatches)
			}
		}
	}
}
