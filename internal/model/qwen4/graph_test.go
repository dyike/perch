//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute/hip"
)

// 同一进程内交替测量，避免在共享显存机器上装入两份模型。
func TestWholeDecodeGraph(t *testing.T) {
	if os.Getenv("PERCH_TEST_GRAPH") != "1" {
		t.Skip("run scripts/test-decode-graph")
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
	m.DeviceDecode = true
	p.WMMA, p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown = true, true, true, true, true
	if err := m.Prepare(p); err != nil {
		t.Fatal(err)
	}
	if _, err := p.PrepareTiles(m.DenseQ8()); err != nil {
		t.Fatal(err)
	}
	if _, ok, err := p.PrepareDecodeExperts(m.RoutedMatrices(), RoutedExpertCount); err != nil || !ok {
		t.Fatalf("full preload: %v %v", ok, err)
	}
	if err := p.SetMapped(true); err != nil {
		t.Fatal(err)
	}
	if err := m.EnableDecodeGraph(); err != nil {
		t.Fatal(err)
	}
	decoder := m.decoder
	var launches uint64
	run := func(ids []int, n int, graph bool) Result {
		t.Helper()
		m.decoder = nil
		if graph {
			m.decoder = decoder
		}
		r, err := m.RunIDs(ids, n)
		if err != nil {
			t.Fatal(err)
		}
		if graph {
			launches += uint64(len(r.IDs) - 1)
		}
		if a, b := p.DecodeStats(); a != launches || b != launches {
			t.Fatalf("expected %d launches and syncs, got %d %d", launches, a, b)
		}
		return r
	}
	river := os.Getenv("PERCH_RIVER")
	bridge := os.Getenv("PERCH_BRIDGE")
	for _, text := range []string{river, bridge, bridge + " " + bridge + " " + bridge + " " + bridge} {
		ids, err := m.Encode(text)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i <= 5; i++ {
			var base, graph Result
			if i%2 == 0 {
				base = run(ids, 16, false)
				graph = run(ids, 16, true)
			} else {
				graph = run(ids, 16, true)
				base = run(ids, 16, false)
			}
			if !slices.Equal(base.IDs, graph.IDs) {
				t.Fatalf("input=%d step=%d base=%v graph=%v", len(ids), i, base.IDs, graph.IDs)
			}
			if i > 0 {
				fmt.Printf("GRAPH,%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n", len(ids), i, len(graph.IDs), base.First.Seconds()*1000, graph.First.Seconds()*1000, float64(len(base.IDs)-1)/base.Decode.Seconds(), float64(len(graph.IDs)-1)/graph.Decode.Seconds())
			}
		}
	}
	m.ReusePrefix = true
	var expected []int
	for _, graph := range []bool{false, true} {
		m.ClearPrefix()
		messages := []Message{{"user", "我的代号是松树。只回复收到。"}}
		ids, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		first := run(ids, 32, graph)
		if !first.Stopped {
			t.Fatal("expected EOS")
		}
		messages = append(messages, Message{"assistant", m.Decode(first.IDs[:len(first.IDs)-1])}, Message{"user", "我的代号是什么？"})
		follow, err := m.ChatIDs(messages)
		if err != nil {
			t.Fatal(err)
		}
		second := run(follow, 32, graph)
		if second.Cached != len(ids)+len(first.IDs)-1 {
			t.Fatalf("cache miss: %d", second.Cached)
		}
		all := append(first.IDs, second.IDs...)
		if graph && !slices.Equal(expected, all) {
			t.Fatalf("continuation differs %v %v", expected, all)
		}
		expected = all
	}
	t.Logf("graph launches=%d syncs=%d", launches, launches)
}
