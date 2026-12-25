package qwen4

import (
	"encoding/binary"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/dyike/perch/internal/compute"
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
	rows := make(vector, (9+compute.FlashNextVerifyRows)*wide)
	for i := range rows {
		rows[i] = float32(i)
	}
	tokens := []int{23, 248044, 47, 51, 52, 248044, 54}
	want := [][2]uint64{{23, 17}, {248044, 248044}, {47, 248044}, {51, 47}, {52, 51}, {248044, 248044}, {54, 248044}}
	for n := 2; n <= compute.FlashNextVerifyRows; n++ {
		for keep := 1; keep < n; keep++ {
			q := session{pleHistory: slices.Clone(rows[n*wide : (n+9)*wide])}
			q.restoreFlashPLE(rows[wide:n*wide], [2]uint64{17, 13}, tokens[:keep])
			if q.prev != want[keep-1] || !slices.Equal(q.pleHistory, rows[keep*wide:(keep+9)*wide]) {
				t.Fatalf("verify %d keep %d: wrong history or prev %v", n, keep, q.prev)
			}
		}
	}
}

func TestFlashNextPLEInput(t *testing.T) {
	const rows, cols = 127, flashWidth / 16
	emb := &tensor{kind: f32, rows: rows, cols: cols, stride: cols * 4, data: make([]byte, rows*cols*4)}
	for i := range rows {
		binary.LittleEndian.PutUint32(emb.data[i*emb.stride:], math.Float32bits(float32(i+1)))
	}
	m := &Model{tensors: map[string]*tensor{"per_layer_token_embd.weight": emb}, mult: []uint64{17, 23, 47}, mod: make([]uint64, 16), offset: make([]uint64, 16)}
	for h := range m.mod {
		m.mod[h] = rows
	}
	q := &session{Model: m, prev: [2]uint64{7, 19}}
	for _, n := range []int{128, 257, 1025} {
		ids := make([]int, n)
		for j := range ids {
			ids[j] = j + 11
		}
		// Place EOS on both sides of worker boundaries, including a
		// consecutive pair, and carry history into the next batch.
		for w := 2; w <= 8; w++ {
			if n/w >= 64 {
				ids[n/w-1], ids[n/w] = 248044, 248044
			}
		}
		ids[n-2] = 248044
		want, got := make(vector, n*flashWidth), make(vector, n*flashWidth)
		end := q.gatherPLE(ids, want, nil, q.prev)
		if prev := q.flashPLEInput(ids, got); prev != end || !slices.Equal(got, want) {
			t.Fatalf("n=%d history=%v want %v or lookup mismatch", n, prev, end)
		}
		if end != [2]uint64{uint64(ids[n-1]), 248044} {
			t.Fatal("bad EOS history")
		}
		q.prev = end
	}
}

func TestFlashNextMTPDepth(t *testing.T) {
	var s FlashNextSession
	if s.SetMTPDepth(3) == nil {
		t.Fatal("depth without predictor")
	}
	d := new(flashPredictor)
	s.draft = d
	if s.SetMTPDepth(0) != nil || s.SetMTPDepth(-1) == nil || s.SetMTPDepth(8) == nil {
		t.Fatal("invalid depth validation")
	}
	initial := d.depth
	if initial < 1 || initial > 7 {
		t.Fatalf("unexpected initial adaptive depth=%d", initial)
	}
	// Full acceptance probes deeper up to 7.
	d.observe(initial, initial)
	if d.depth <= initial && initial < 7 {
		t.Fatalf("expected probe deeper than %d, got %d", initial, d.depth)
	}
	for range 4 {
		d.observe(d.depth, d.depth)
	}
	if d.depth != 7 {
		t.Fatalf("repeated full acceptance depth=%d want 7", d.depth)
	}
	// Repeated rejections at depth 0 narrow back down.
	for range 6 {
		d.observe(0, d.depth)
	}
	if d.depth > 2 {
		t.Fatalf("repeated rejections did not narrow depth=%d", d.depth)
	}
	d.resetDepth()
	if d.depth != initial || d.ctrl.explored != 0 {
		t.Fatal("new prompt inherited depth")
	}
	for depth := 1; depth <= 7; depth++ {
		if err := s.SetMTPDepth(depth); err != nil {
			t.Fatal(err)
		}
		d.proposed = depth
		d.observe(0, depth)
		d.resetDepth()
		if d.depth != depth {
			t.Fatalf("manual limit changed to %d", d.depth)
		}
	}
}

func TestFlashNextContinuation(t *testing.T) {
	var d flashPredictor
	vocab := make([]string, 25)
	for i := range 10 {
		vocab[15+i] = string('0' + rune(i))
	}
	check := func(limit int, want ...int) {
		t.Helper()
		if got := d.continuation(limit, vocab); !slices.Equal(got, want) {
			t.Fatalf("limit=%d got %v want %v", limit, got, want)
		}
	}
	d.resetHistory([]int{16, 11, 17, 11})
	d.history = append(d.history, 18, 11)
	check(7) // Don't count fields in the prompt.
	d.resetHistory(nil)
	d.history = append(d.history, 16, 11, 17, 11, 18, 11)
	check(2)
	check(3, 19, 11, 20)
	check(7, 19, 11, 20, 11, 21, 11, 22)

	prefix := []int{30, 31, 32, 33, 34, 35}
	prompt := append(make([]int, 4096), prefix...)
	prompt = append(prompt, 36, 37, 38, 248044, 39, 40, 41)
	d.resetHistory(prompt)
	d.history = append(d.history, prefix...)
	check(7, 36, 37, 38)
	d.resetHistory(make([]int, len(prompt)))
	d.history = append(d.history, prefix...)
	check(7)
}

func TestFlashNextExtendDraft(t *testing.T) {
	var d flashPredictor
	// The prompt has two possible continuations after five tokens.
	// A draft token disambiguates them without entering confirmed history.
	prompt := []int{30, 31, 32, 33, 34, 35, 36, 37, 248044, 30, 31, 32, 33, 34, 40, 41, 42}
	d.resetHistory(prompt)
	d.history = append(d.history, prompt[:5]...)
	before := slices.Clone(d.history)
	if got := d.continuation(3, nil); len(got) != 0 {
		t.Fatalf("ambiguous anchor got %v", got)
	}
	for _, tc := range []struct {
		guess, limit int
		want         []int
	}{
		{35, 1, nil},
		{35, 2, []int{36}},
		{35, 3, []int{36, 37}},
		{40, 3, []int{41, 42}},
		{39, 3, nil},
		{248044, 3, nil},
		{248046, 3, nil},
	} {
		got := d.extendDraft([]int{34, tc.guess}, tc.limit)
		if !slices.Equal(got, tc.want) || !slices.Equal(d.history, before) {
			t.Fatalf("guess=%d limit=%d got=%v want=%v history=%v", tc.guess, tc.limit, got, tc.want, d.history)
		}
	}
}

func TestFlashNextDraftLimits(t *testing.T) {
	d := flashPredictor{depth: 3}
	for _, adaptive := range []bool{false, true} {
		d.adaptive = adaptive
		for room := 0; room <= 9; room++ {
			neural, copied := d.draftLimits(room)
			want := min(room, 3)
			if adaptive {
				want = min(room, 7)
			}
			if neural != min(room, 3) || copied != want {
				t.Fatalf("adaptive=%t room=%d neural=%d copied=%d", adaptive, room, neural, copied)
			}
		}
	}
}

func TestFlashNextContinuationThreshold(t *testing.T) {
	d := flashPredictor{depth: 7}
	d.resetHistory([]int{compute.FlashNextFastRows})
	check := func(want bool) {
		t.Helper()
		if got := d.cumulativeDraft(); got != want {
			t.Fatalf("depth=%d adaptive=%t output=%v cumulative=%t want %v", d.depth, d.adaptive, d.history[d.lookup.requestStart:], got, want)
		}
	}
	check(false) // Ignore the prompt.
	d.history = append(d.history, compute.FlashNextFastRows, 220)
	check(true)
	d.adaptive = true
	check(false)
	d.adaptive = false
	d.depth = 3
	check(false)
	d.depth = 7
	d.history = append(d.history, make([]int, 15)...)
	check(false)
	d.history = append(d.history, compute.FlashNextSketchRows-1)
	check(true)
	d.resetHistory(nil)
	check(false)
}

func TestFlashNextDraftConfidence(t *testing.T) {
	// With 0.8 per guess, two guesses bring the product below 0.65.
	if !continueFlashDraft(true, .8, .8) || continueFlashDraft(true, .8, .8*.8) {
		t.Fatal("wide draft should stop after the second guess")
	}
	if !continueFlashDraft(false, .75, .5) || continueFlashDraft(false, .74, .74) {
		t.Fatal("standard draft should consider only the last guess")
	}
}
