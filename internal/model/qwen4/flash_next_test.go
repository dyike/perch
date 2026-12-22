package qwen4

import (
	"os"
	"slices"
	"testing"
)

func TestQ51(t *testing.T) {
	b := make([]byte, rowBytes(q5_1, 64))
	// d=0.5, m=-1, high bits on columns 0, 15, 16 and 31.
	copy(b, []byte{0, 0x38, 0, 0xbc, 1, 128, 1, 128})
	copy(b[24:], []byte{0, 0x3c})
	for i := range 16 {
		b[8+i] = byte(i | (15-i)<<4)
		b[32+i] = 0x21
	}
	var y [64]float32
	unpack(q5_1, b, y[:])
	for i := range 16 {
		high := 0
		if i == 0 || i == 15 {
			high = 16
		}
		if y[i] != float32(high+i)/2-1 || y[16+i] != float32(high+15-i)/2-1 || y[32+i] != 1 || y[48+i] != 2 {
			t.Fatalf("pair %d: %v", i, y)
		}
	}
}

func openTestFlashNext(t *testing.T) *FlashNextWeights {
	t.Helper()
	path := os.Getenv("PERCH_FLASH_NEXT_DIR")
	if path == "" {
		t.Skip("set PERCH_FLASH_NEXT_DIR")
	}
	w, err := OpenFlashNext(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := w.Close(); err != nil {
			t.Error(err)
		}
	})
	return w
}

func TestFlashNextWeights(t *testing.T) {
	w := openTestFlashNext(t)
	m := w.file
	if len(m.tensors) != 1224 || len(m.tokens) != 248320 {
		t.Fatalf("tensors=%d tokens=%d", len(m.tensors), len(m.tokens))
	}
	if _, err := m.Encode("你好，Flash-Next 123!"); err != nil {
		t.Fatal(err)
	}
	emb := m.matrix("per_layer_token_embd")
	if emb.Kind != iq4 || emb.Cols != 160 || emb.Rows != 320001536 {
		t.Fatal("unexpected embedding table")
	}
	n := 0
	for i := range 48 {
		e, r, err := w.Experts(i)
		if err != nil || r.Kind != f32 || r.Cols != 2560 || r.Rows != 512 || e.Routed.Gate.Cols != 2560 || e.Routed.Up.Rows != 640 || e.Routed.Down.Rows != 2560 || e.Routed.Down.Cols != 640 {
			t.Fatalf("unexpected layer %d", i)
		}
		if e.Routed.Down.Kind == q5_1 {
			n++
		}
	}
	if n != 43 {
		t.Fatalf("Q5_1 layers=%d", n)
	}
	if _, _, err := w.Experts(48); err == nil {
		t.Fatal("accepted MTP layer in trunk")
	}
}

func TestFlashNextRejectsInvalidInput(t *testing.T) {
	s := &FlashNextSession{w: &FlashNextWeights{file: &Model{tokens: []string{"a"}}}, capacity: 2048, seq: &session{pos: 2047}}
	for _, ids := range [][]int{nil, {-1}, {1}, {0, 0}} {
		if _, err := s.Next(false, ids); err == nil || s.seq.pos != 2047 {
			t.Fatalf("invalid continuation accepted or changed history: %v", ids)
		}
	}
	if _, err := s.Next(true, []int{1}); err == nil || s.seq.pos != 2047 {
		t.Fatal("invalid reset changed history")
	}
}

func TestFlashNextRestorePLE(t *testing.T) {
	const wide = 4 * flashWidth
	rows := make(vector, 13*wide)
	for i := range rows {
		rows[i] = float32(i)
	}
	tokens := []int{23, 248044, 47, 51}
	want := [][2]uint64{{23, 17}, {248044, 248044}, {47, 248044}}
	for n := 2; n <= 4; n++ {
		for keep := 1; keep < n; keep++ {
			q := session{pleHistory: slices.Clone(rows[n*wide : (n+9)*wide])}
			q.restoreFlashPLE(rows[wide:n*wide], [2]uint64{17, 13}, tokens[:keep])
			if q.prev != want[keep-1] || !slices.Equal(q.pleHistory, rows[keep*wide:(keep+9)*wide]) {
				t.Fatalf("verify %d keep %d: wrong history or prev %v", n, keep, q.prev)
			}
		}
	}
}
