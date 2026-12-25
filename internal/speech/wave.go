package speech

import (
	"errors"
	"math"
	"strconv"
)

const samplesPerFrame = 1920

type codes [16]int
type vocoder struct {
	*Engine
	pre *decoder
	// Left context in channel-last layout, private to this utterance.
	history map[string]matrix
	pool    matrix
	used    int
}

// Keep the causal state outside decode's temporary arena. The fixed decoder
// has three seven-tap dilated filters at each width (dilations 1, 3 and 9),
// two seven-tap depthwise layers and one previous row per overlapping upsampler.
func (g *Engine) newVocoder(limit int) *vocoder {
	const channels = 768 + 384 + 192 + 96
	const elements = 2*512 + 2*6*1024 + 6*1024 + 2*channels + 6*(1+3+9)*channels + 6*96
	return &vocoder{Engine: g, pre: g.decoder("decoder.pre_transformer", 8, 512, limit), history: make(map[string]matrix), pool: g.buf(elements, 1)}
}

func (v *vocoder) filter(x matrix, name string, taps, dilation, stride int) matrix {
	w, b := v.weight(name+".weight"), v.weight(name+".bias")
	m := b.size()
	if w.size() != x.k*m*taps && dilation != 0 || dilation == 0 && (w.size() != x.k*7 || m != x.k) {
		panic(errors.New("invalid speech convolution"))
	}
	// Dilation zero selects the depthwise kernel, whose taps are one row apart.
	past := (taps - 1) * max(1, dilation)
	if stride > 0 {
		past = taps/stride - 1
	}
	old := v.history[name]
	skip := old.n
	if skip > 0 {
		joined := v.buf(x.n+skip, x.k)
		v.copy(joined.rows(0, skip), old)
		v.copy(joined.rows(skip, x.n), x)
		x = joined
	}
	if past > 0 {
		if old.p == 0 {
			old = v.pool.rows(v.used, past*x.k).reshape(x.k)
			v.used += past * x.k
		}
		old.n = min(past, x.n)
		v.copy(old, x.rows(x.n-old.n, old.n))
		v.history[name] = old
	}
	step := max(stride, 1)
	y := v.buf(x.n*step, m)
	mark := v.top
	tmp := matrix{}
	if dilation != 0 {
		cols := x.k * taps
		if stride != 0 {
			cols = m * taps
		}
		tmp = v.buf(x.n, cols)
	}
	check(v.conv(v.h, x.p, w.p, y.p, tmp.p, int32(x.n), int32(x.k), int32(m), int32(taps), int32(dilation), int32(stride)))
	v.top = mark
	v.apply(y, b, matrix{}, 0)
	return y.rows(skip*step, (x.n-skip)*step)
}

func (v *vocoder) snake(x matrix, p string) { v.apply(x, v.weight(p+".alpha"), v.weight(p+".beta"), 4) }

// Keep the checkpoint codebooks on device. Each frame needs only one row
// from each table, so normalizing all 32 MiB up front wastes the first request.
func (g *Engine) loadBooks() {
	for i := range g.books {
		part, j := "rest", i-1
		if i == 0 {
			part, j = "first", 0
		}
		p := "decoder.quantizer.rvq_" + part + ".vq.layers." + strconv.Itoa(j) + "._codebook."
		table, counts := g.weight(p+"embedding_sum"), g.weight(p+"cluster_usage")
		if table.n != 2048 || table.k != 256 || counts.size() != 2048 {
			panic(errors.New("invalid speech codebook dimensions"))
		}
		g.books[i] = [2]uintptr{table.p, counts.p}
	}
}

func (v *vocoder) quantize(frames []codes) matrix {
	ids := make([]float32, len(frames)*16)
	for i, frame := range frames {
		for j, id := range frame {
			if id < 0 || id >= 2048 {
				panic(errors.New("invalid speech code"))
			}
			ids[i*16+j] = float32(id)
		}
	}
	n := len(frames)
	rows := v.buf(2*n, 256)
	check(v.lookupCodes(&v.books, v.put(ids, 16).p, rows.p, int32(n)))
	sum := v.fc(rows.rows(0, n), "decoder.quantizer.rvq_first.output_proj")
	rest := v.fc(rows.rows(n, n), "decoder.quantizer.rvq_rest.output_proj")
	v.apply(sum, rest, matrix{}, 3)
	return sum
}

func (v *vocoder) decode(frames []codes) []byte {
	mark := v.top
	defer func() { v.top = mark }()
	x := v.filter(v.quantize(frames), "decoder.pre_conv.conv", 3, 1, 0)
	x = v.fc(x, "decoder.pre_transformer.input_proj")
	x = v.fc(v.forward(v.pre, x), "decoder.pre_transformer.output_proj")
	for i := range 2 {
		p := "decoder.upsample." + strconv.Itoa(i) + "."
		x = v.filter(x, p+"0.conv", 2, 1, 2)
		p += "1."
		branch := v.norm(v.filter(x, p+"dwconv.conv", 7, 0, 0), p+"norm", 0)
		branch = v.fc(branch, p+"pwconv1")
		v.apply(branch, matrix{}, matrix{}, 1)
		v.apply(x, v.fc(branch, p+"pwconv2"), v.weight(p+"gamma"), 3)
	}
	x = v.filter(x, "decoder.decoder.0.conv", 7, 1, 0)
	for i, stride := range []int{8, 5, 4, 3} {
		p := "decoder.decoder." + strconv.Itoa(i+1) + ".block."
		v.snake(x, p+"0")
		x = v.filter(x, p+"1.conv", 2*stride, 1, stride)
		scratch := v.top
		for j, d := range []int{1, 3, 9} {
			b := p + strconv.Itoa(j+2) + "."
			y := v.buf(x.n, x.k)
			v.copy(y, x)
			v.snake(y, b+"act1")
			y = v.filter(y, b+"conv1.conv", 7, d, 0)
			v.snake(y, b+"act2")
			v.apply(x, v.fc(y, b+"conv2.conv"), matrix{}, 3)
			v.top = scratch
		}
	}
	v.snake(x, "decoder.decoder.5")
	wave := v.get(v.filter(x, "decoder.decoder.6.conv", 7, 1, 0))
	pcm := make([]byte, len(wave)*2)
	for i, s := range wave {
		if math.IsNaN(float64(s)) {
			panic(errors.New("invalid speech samples"))
		}
		value := int16(math.Round(float64(max(-1, min(1, s))) * 32767))
		pcm[i*2], pcm[i*2+1] = byte(value), byte(value>>8)
	}
	return pcm
}
