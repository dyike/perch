package speech

import (
	"errors"
	"fmt"
	"strconv"
)

type decoder struct {
	prefix                       string
	layers, width, capacity, pos int
	keys, values                 []matrix
}

func (g *Engine) decoder(prefix string, layers, width, capacity int) *decoder {
	d := &decoder{prefix: prefix, layers: layers, width: width, capacity: capacity}
	for range layers {
		d.keys = append(d.keys, g.buf(capacity, 1024))
		d.values = append(d.values, g.buf(capacity, 1024))
	}
	return d
}

func (g *Engine) embed(name string, ids []int) matrix {
	w := g.packed[name+".weight"]
	if w.p == 0 {
		panic(fmt.Errorf("missing embedding %s", name))
	}
	y := g.buf(len(ids), w.k)
	for i, id := range ids {
		if id < 0 || id >= w.n {
			panic(errors.New("speech token out of range"))
		}
		check(g.point(y.rows(i, 1).p, w.p+uintptr(2*id*w.k), 0, int32(w.k), 1, 6))
	}
	return y
}

func (g *Engine) attn(q, k, v matrix, pos, d, window int) matrix {
	if q.k != 16*d || k.k != v.k || k.n != v.n || k.n < pos+q.n || k.k != 1024 {
		panic(errors.New("invalid speech attention dimensions"))
	}
	out := g.buf(q.n, q.k)
	check(g.attention(q.p, k.p, v.p, out.p, int32(q.n), int32(pos), int32(k.k/d), int32(d), int32(window)))
	return out
}

// The ASR decoder, talker and residual code predictor use QK normalization.
// The waveform decoder instead applies learned scales on the residual branches.
func (g *Engine) forward(d *decoder, x matrix) matrix {
	if d.pos+x.n > d.capacity || x.k != d.width {
		panic(errors.New("speech context or width exceeded"))
	}
	head, theta, window, eps := 128, 1000000, 2048, 0
	if d.width == 512 {
		head, theta, window, eps = 64, 10000, 72, 1
	}
	mark := g.top
	for i := range d.layers {
		p := d.prefix + ".layers." + strconv.Itoa(i) + "."
		a := p + "self_attn."
		h := g.norm(x, p+"input_layernorm", eps)
		q, k, v := g.fc(h, a+"q_proj"), g.fc(h, a+"k_proj"), g.fc(h, a+"v_proj")
		if head == 128 {
			q = g.norm(q.reshape(head), a+"q_norm", 0).reshape(2048)
			k = g.norm(k.reshape(head), a+"k_norm", 0).reshape(1024)
		}
		for _, m := range []matrix{q, k} {
			check(g.rope(m.p, int32(m.n), int32(m.k/head), int32(head), int32(d.pos), int32(theta)))
		}
		g.copy(d.keys[i].rows(d.pos, x.n), k)
		g.copy(d.values[i].rows(d.pos, x.n), v)
		y := g.attn(q, d.keys[i], d.values[i], d.pos, head, window)
		g.apply(x, g.fc(y, a+"o_proj"), g.weights[p+"self_attn_layer_scale.scale"], 3)
		g.top = mark
		h = g.norm(x, p+"post_attention_layernorm", eps)
		gate := g.fc(h, p+"mlp.gate_proj")
		g.apply(gate, g.fc(h, p+"mlp.up_proj"), matrix{}, 2)
		g.apply(x, g.fc(gate, p+"mlp.down_proj"), g.weights[p+"mlp_layer_scale.scale"], 3)
		g.top = mark
	}
	d.pos += x.n
	return g.norm(x, d.prefix+".norm", eps)
}
