//go:build hip

package speech

import (
	"encoding/binary"
	"math"
	"os"
	"slices"
	"strconv"
	"testing"
)

func TestSpeechGPU(t *testing.T) {
	dir := os.Getenv("PERCH_TTS_DIR")
	if dir == "" {
		t.Skip("set PERCH_TTS_DIR and run scripts/build-speech")
	}
	t.Chdir("../..")
	g, err := Open(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	testCompactHead(t, g)
	testPromptProjection(t, g, "talker.model.layers.0.self_attn.q_proj", 2048)
	testPromptProjection(t, g, "talker.model.layers.1.self_attn.q_proj", 2048)
	testPromptProjection(t, g, "talker.model.layers.0.mlp.down_proj", 6144)
	testPromptProjection(t, g, predictor+"model.layers.0.self_attn.q_proj", 1024)
	testCodebooks(t, g)
	testGroupedDecode(t, g, "talker.model", 2048)
	testGroupedDecode(t, g, predictor+"model", 1024)
	scores := make([]float32, 151936)
	scores[2049], scores[150000] = 1, 1
	if id := g.bestToken(g.put(scores, len(scores))); id != 2049 {
		t.Fatalf("argmax tie: %d", id)
	}
	frames := make([]codes, 12)
	for i := range frames {
		for j := range frames[i] {
			frames[i][j] = (i*17 + j*67) % 2048
		}
	}
	g.top = 0
	full := g.newVocoder(len(frames)).decode(frames)
	g.top = 0
	v := g.newVocoder(len(frames))
	split := append(v.decode(frames[:1]), v.decode(frames[1:])...)
	if len(full) != len(frames)*samplesPerFrame*2 || len(full) != len(split) {
		t.Fatal("incorrect PCM length")
	}
	peak := 0
	for i := 0; i < len(full); i += 2 {
		a := int(int16(binary.LittleEndian.Uint16(full[i:])))
		b := int(int16(binary.LittleEndian.Uint16(split[i:])))
		peak = max(peak, a-b, b-a)
	}
	if peak > 2 {
		t.Fatalf("PCM differs by %d across chunk sizes", peak)
	}
}

// A single nonzero input selects a column up to WMMA rounding.
// Check both halves of a wave and partial prompt tiles.
func testPromptProjection(t *testing.T, g *Engine, name string, width int) {
	t.Helper()

	for _, n := range []int{2, 3, 16, 17, 31, 32, 33, 145} {
		g.top = 0
		x := make([]float32, n*width)
		for i := range n {
			x[i*width+(i*83)%width] = 1
		}
		input := g.put(x, width)
		got := g.get(g.fc(input, name))
		for i := range n {
			ref := g.get(g.fc(input.rows(i, 1), name))
			for j, w := range ref {
				v := got[i*2048+j]
				if diff := math.Abs(float64(v - w)); !(diff <= 1e-6*math.Abs(float64(w))) {
					t.Fatalf("projection %d rows at [%d,%d]: %g vs %g", n, i, j, v, w)
				}
			}
		}
	}
}

func testGroupedDecode(t *testing.T, g *Engine, prefix string, width int) {
	t.Helper()
	g.top = 0
	a := prefix + ".layers.0."
	x := make([]float32, width)
	for i := range x {
		x[i] = float32(i%31-15) / 16
	}
	h := g.put(x, width)
	keys, values := g.buf(1, 1024), g.buf(1, 1024)
	q := g.groupedAttention(h, a+"self_attn.", keys, values, 37)
	if q.p == 0 {
		// The projection dispatcher must fall back when an outlier makes
		// just one matrix in the group dense. Exercise a uniform layer too.
		stride := func(part string) int { return g.packed[a+"self_attn."+part+"_proj.weight"].stride }
		if stride("q") == stride("k") && stride("k") == stride("v") {
			t.Fatal("expected grouped QKV")
		}
		a = prefix + ".layers.1."
		q = g.groupedAttention(h, a+"self_attn.", keys, values, 37)
		if q.p == 0 {
			t.Fatal("no uniform QKV group")
		}
	}
	for _, name := range []string{a + "self_attn.o_proj", a + "mlp.down_proj"} {
		k := g.packed[name+".weight"].k
		input := make([]float32, 2*k)
		for i := range input {
			input[i] = float32(i%37-18) / 32
		}
		pair := g.put(input, k)
		both := g.get(g.fc(pair, name))
		for i := range 2 {
			src := pair.rows(i, 1)
			projected := g.fc(src, name)
			if !slices.Equal(both[i*width:(i+1)*width], g.get(projected)) {
				t.Fatalf("%s paired projection differs at row %d", name, i)
			}
			got, want := g.put(x, width), g.put(x, width)
			g.residual(got, src, name, matrix{})
			g.apply(want, projected, matrix{}, 3)
			if !slices.Equal(g.get(got), g.get(want)) {
				t.Fatalf("%s fused residual differs", name)
			}
		}
	}
	gate, up := g.gateUp(h, a+"mlp.")
	for name, got := range map[string]matrix{"self_attn.q": q, "self_attn.k": keys, "self_attn.v": values, "mlp.gate": gate, "mlp.up": up} {
		ref := g.fc(h, a+name+"_proj")
		if name == "self_attn.q" || name == "self_attn.k" {
			ref = g.norm(ref.reshape(128), a+name+"_norm", 0)
			check(g.rope(ref.p, 1, int32(ref.n), 128, 37, 1000000))
		}
		want := g.get(ref)
		for i, v := range g.get(got) {
			if diff := math.Abs(float64(v - want[i])); !(diff <= 1e-5) {
				t.Fatalf("%s %s at %d: %g vs %g", prefix, name, i, v, want[i])
			}
		}
	}
}

func testCodebooks(t *testing.T, g *Engine) {
	t.Helper()
	g.top = 0
	const n = 3
	ids := make([]float32, 16*n)
	want := make([]float32, 2*n*256)
	for group := range 16 {
		key := "decoder.quantizer.rvq_rest.vq.layers." + strconv.Itoa(group-1)
		if group == 0 {
			key = "decoder.quantizer.rvq_first.vq.layers.0"
		}
		table := g.weight(key + "._codebook.embedding_sum")
		counts := g.get(g.weight(key + "._codebook.cluster_usage"))
		for frame, id := range []int{0, 123 + group, 2047} {
			ids[frame*16+group] = float32(id)
			row := frame
			if group > 0 {
				row += n
			}
			for i, v := range g.get(table.rows(id, 1)) {
				want[row*256+i] += v / max(1e-5, counts[id])
			}
		}
	}
	rows := g.buf(2*n, 256)
	check(g.lookupCodes(&g.books, g.put(ids, 16).p, rows.p, n))
	for i, v := range g.get(rows) {
		if diff := math.Abs(float64(v - want[i])); !(diff <= 1e-6) {
			t.Fatalf("codebook element %d: %g vs %g", i, v, want[i])
		}
	}
}

// Compare a compact head shard and its dense fallback in one vocabulary.
// Exercise both signs, all five variable exponent bits and all mantissas.
func testCompactHead(t *testing.T, g *Engine) {
	t.Helper()
	const width, rows = 2048, 32
	raw := make([]byte, 2*rows*width)
	for i := range rows * width {
		v := uint16((i/4*137 + i%4*73) % 8192)
		binary.LittleEndian.PutUint16(raw[i*2:], 0x3000|(v&0xfff)|(v>>12)<<15)
	}
	packed := g.loadVectors(raw, rows, width, false)
	// An outlier anywhere, including the final lane, must preserve the full shard.
	binary.LittleEndian.PutUint16(raw[len(raw)-2:], 0)
	dense := g.loadVectors(raw, rows, width, false)
	if packed.stride != 0 || dense.stride != width {
		t.Fatal("incorrect projection layout selection")
	}
	g.asrHead = []packedWeight{packed, dense}
	defer func() { g.asrHead = nil }()
	g.top = 0
	x := make([]float32, width)
	for i := range x {
		x[i] = float32((i*97)%251-125) / 128
	}
	x[width-1] = 0
	scores := g.get(g.asrScores(g.put(x, width)))
	if !slices.Equal(scores[:rows], scores[rows:]) {
		t.Fatal("compact projection changed logits")
	}
	x = make([]float32, width)
	x[width-1] = 1
	scores = g.get(g.asrScores(g.put(x, width)))
	if scores[rows-1] == 0 || scores[2*rows-1] != 0 {
		t.Fatal("outlier overwritten")
	}
}
