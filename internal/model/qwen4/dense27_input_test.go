package qwen4

import (
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
)

func TestDense27Input(t *testing.T) {
	const width = 32
	e := compute.PackedMatrix{Kind: f32, Rows: 17, Cols: width, Data: make([]byte, 17*width*4)}
	for i := range len(e.Data) / 4 {
		binary.LittleEndian.PutUint32(e.Data[i*4:], math.Float32bits(float32(i%23)-11))
	}
	d := &denseDraft{en: make([]float32, width), hn: make([]float32, width)}
	for i := range width {
		d.en[i] = float32(i + 1)
		d.hn[i] = float32(width - i)
	}
	s := &Dense27Session{embedding: e, draft: d}
	for _, n := range []int{1, 127, 128, 781, 4096, 3} {
		ids, h := make([]int, n), make([]float32, n*width)
		for i := range ids {
			ids[i] = i % 17
		}
		for i := range h {
			h[i] = float32(i%31) - 13
		}
		orig := slices.Clone(h)
		for _, draft := range []bool{false, true} {
			var hidden []float32
			if draft {
				hidden = h
			}
			if err := s.prepareInput(ids, hidden); err != nil {
				t.Fatal(err)
			}
			var want []float32
			for i, id := range ids {
				row := make([]float32, width)
				unpack(e.Kind, e.Data[id*width*4:], row)
				if draft {
					norm(row, d.en)
				}
				want = append(want, row...)
				if draft {
					state := slices.Clone(orig[i*width : (i+1)*width])
					norm(state, d.hn)
					want = append(want, state...)
				}
			}
			if !slices.Equal(want, s.buf) || !slices.Equal(orig, h) {
				t.Fatalf("n=%d draft=%t", n, draft)
			}
		}
	}
	if s.embed([]int{17}) == nil || s.prepareInput([]int{1}, []float32{0}) == nil {
		t.Fatal("invalid input accepted")
	}
}

// Isolate host input preparation from GPU execution.
type inputOnly27 struct{ compute.Dense27MTP }

func (inputOnly27) Draft(pos int, input, hidden []float32) (int, error) { return 0, nil }

func BenchmarkDense27Input(b *testing.B) {
	path := os.Getenv("PERCH_QWEN38_GGUF")
	if path == "" {
		b.Skip("set PERCH_QWEN38_GGUF")
	}
	w, err := OpenDense27(path)
	if err != nil {
		b.Fatal(err)
	}
	defer w.Close()
	m := w.file
	s := &Dense27Session{
		embedding: m.matrix("token_embd"),
		draft: &denseDraft{
			gpu: inputOnly27{},
			en:  m.tensors["blk.64.nextn.enorm.weight"].values(),
			hn:  m.tensors["blk.64.nextn.hnorm.weight"].values(),
		},
	}
	ids := make([]int, 4096)
	for i := range ids {
		ids[i] = (i * 137) % s.embedding.Rows
	}
	h := make([]float32, len(ids)*dense27Width)
	for i := range h {
		h[i] = float32(i%31) / 32
	}
	b.ReportAllocs()
	for b.Loop() {
		if err := s.embed(ids); err != nil {
			b.Fatal(err)
		}
		if _, _, err := s.predict(0, ids, h); err != nil {
			b.Fatal(err)
		}
	}
}
