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
	g.embedInto(y, w, ids)
	return y
}

func (g *Engine) embedInto(y matrix, w packedWeight, ids []int) {
	if w.k != y.k || len(ids) != y.n {
		panic(errors.New("invalid speech embedding dimensions"))
	}
	for i, id := range ids {
		if id < 0 || id >= w.n {
			panic(errors.New("speech token out of range"))
		}
		check(g.point(y.rows(i, 1).p, w.p+uintptr(2*id*w.stride), 0, int32(w.k), 1, 6))
	}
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
		keys, values := d.keys[i].rows(d.pos, x.n), d.values[i].rows(d.pos, x.n)
		q := g.groupedAttention(h, a, keys, values, d.pos)
		if q.p == 0 {
			var k, v matrix
			q, k, v = g.fc(h, a+"q_proj"), g.fc(h, a+"k_proj"), g.fc(h, a+"v_proj")
			if head == 128 {
				q = g.norm(q.reshape(head), a+"q_norm", 0).reshape(2048)
				k = g.norm(k.reshape(head), a+"k_norm", 0).reshape(1024)
			}
			for _, m := range []matrix{q, k} {
				check(g.rope(m.p, int32(m.n), int32(m.k/head), int32(head), int32(d.pos), int32(theta)))
			}
			g.copy(keys, k)
			g.copy(values, v)
		}
		y := g.attn(q, d.keys[i], d.values[i], d.pos, head, window)
		g.residual(x, y, a+"o_proj", g.weights[p+"self_attn_layer_scale.scale"])
		g.top = mark
		h = g.norm(x, p+"post_attention_layernorm", eps)
		gate, up := g.gateUp(h, p+"mlp.")
		g.apply(gate, up, matrix{}, 2)
		g.residual(x, gate, p+"mlp.down_proj", g.weights[p+"mlp_layer_scale.scale"])
		g.top = mark
	}
	d.pos += x.n
	return g.norm(x, d.prefix+".norm", eps)
}

// Group only the bias-free BF16 matrices of the talker, predictor and ASR
// decoder. Other layouts use the regular projection and normalization paths.
func (g *Engine) projection(name string, k, m int) packedWeight {
	w := g.packed[name+".weight"]
	if w.k != k || w.n != m || g.weights[name+".bias"].p != 0 {
		return packedWeight{}
	}
	return w
}

func (g *Engine) groupedAttention(h matrix, a string, keys, values matrix, pos int) matrix {
	if h.n != 1 || (h.k != 1024 && h.k != 2048) {
		return matrix{}
	}
	q := g.projection(a+"q_proj", h.k, 2048)
	k := g.projection(a+"k_proj", h.k, 1024)
	v := g.projection(a+"v_proj", h.k, 1024)
	qw, kw := g.weights[a+"q_norm.weight"], g.weights[a+"k_norm.weight"]
	if q.p == 0 || k.p == 0 || v.p == 0 || q.stride != k.stride || k.stride != v.stride {
		return matrix{}
	}
	if qw.size() != 128 || kw.size() != 128 || g.weights[a+"q_norm.bias"].p != 0 || g.weights[a+"k_norm.bias"].p != 0 {
		return matrix{}
	}
	qk := g.buf(3, 1024)
	check(g.projectGroup(h.p, q.p, k.p, v.p, qk.p, values.p, int32(h.k), int32(q.stride)))
	check(g.rotateGroup(qk.p, qw.p, kw.p, keys.p, int32(pos)))
	return qk.rows(0, 2).reshape(2048)
}

func (g *Engine) gateUp(h matrix, p string) (matrix, matrix) {
	if h.n == 1 && (h.k == 1024 || h.k == 2048) {
		gate := g.projection(p+"gate_proj", h.k, 3*h.k)
		up := g.projection(p+"up_proj", h.k, 3*h.k)
		if gate.p != 0 && up.p != 0 && gate.stride == up.stride {
			pair := g.buf(2, 3*h.k)
			check(g.projectGroup(h.p, gate.p, up.p, 0, pair.p, 0, int32(h.k), int32(gate.stride)))
			return pair.rows(0, 1), pair.rows(1, 1)
		}
	}
	return g.fc(h, p+"gate_proj"), g.fc(h, p+"up_proj")
}

func (g *Engine) residual(dst, src matrix, name string, scale matrix) {
	if src.n == 1 && dst.n == 1 && scale.p == 0 && (src.k == 2048 || src.k == 3072 || src.k == 6144) {
		if w := g.projection(name, src.k, dst.k); w.p != 0 {
			check(g.bfAdd(src.p, w.p, dst.p, int32(w.k), int32(w.n), int32(w.stride)))
			return
		}
	}
	g.apply(dst, g.fc(src, name), scale, 3)
}
