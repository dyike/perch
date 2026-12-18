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
