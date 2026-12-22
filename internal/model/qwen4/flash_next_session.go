package qwen4

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/dyike/perch/internal/compute"
)

const flashWidth = 2560

type FlashNextBackend interface {
	Accelerator
	PreparePackedBatch([][]byte) error
	FlashNextMix(compute.PackedMatrix, compute.PackedMatrix, compute.PackedMatrix, []float32, []float32) error
	NewFlashNextGDN(compute.DenseGDNWeights) (func(bool, []float32, []float32) error, error)
	FlashNextMoE(compute.ExpertWeights, compute.PackedMatrix, []float32, []float32) error
}

// FlashNextSession holds one greedy text sequence. The backend owns GPU
// allocations. Keep it and the GGUF mappings alive until inference ends.
type FlashNextSession struct {
	w    *FlashNextWeights
	gpu  FlashNextBackend
	seq  *session
	attn [12]state
	gdn  [48]func(bool, []float32, []float32) error
}

// NewSession uploads the trunk once, leaving the large PLE table mapped
// on the host. Each token reads just sixteen rows from that table.
func (w *FlashNextWeights) NewSession(gpu FlashNextBackend) (*FlashNextSession, error) {
	m := w.file
	if m == nil || gpu == nil {
		return nil, errors.New("closed Flash-Next weights or missing backend")
	}
	s := &FlashNextSession{w: w, gpu: gpu}
	s.seq = &session{Model: &Model{gpu: gpu, tensors: m.tensors, mult: m.mult, mod: m.mod, offset: m.offset}}
	var names []string
	for name, t := range m.tensors {
		// Lookup tables and scalar norms stay on the host. NewFlashNextGDN
		// prepares its own convolution and normalization parameters.
		if name == "token_embd.weight" || name == "per_layer_token_embd.weight" || strings.Contains(name, ".indexer.") {
			continue
		}
		if t.cols == 4 || t.rows == 1 && !strings.HasSuffix(name, ".ffn_gate_inp_shexp.weight") {
			continue
		}
		names = append(names, name)
	}
	slices.Sort(names)
	buffers := make([][]byte, len(names))
	for i, name := range names {
		buffers[i] = m.tensors[name].data
	}
	if err := gpu.PreparePackedBatch(buffers); err != nil {
		return nil, err
	}
	for i := range s.gdn {
		if i%4 == 3 {
			continue
		}
		p := fmt.Sprintf("blk.%d.", i)
		weights := flashGDNWeights(m, p)
		g, err := gpu.NewFlashNextGDN(weights)
		if err != nil {
			return nil, fmt.Errorf("GDN %d: %w", i, err)
		}
		s.gdn[i] = g
	}
	return s, nil
}

func flashGDNWeights(m *Model, p string) compute.DenseGDNWeights {
	return compute.DenseGDNWeights{
		QKV: m.matrix(p + "attn_qkv"), Gate: m.matrix(p + "attn_gate"),
		Alpha: m.matrix(p + "ssm_alpha"), Beta: m.matrix(p + "ssm_beta"),
		Out: m.matrix(p + "ssm_out"), Conv: m.tensors[p+"ssm_conv1d.weight"].data,
		Norm: m.tensors[p+"ssm_norm.weight"].data, A: m.tensors[p+"ssm_a"].data, DT: m.tensors[p+"ssm_dt.bias"].data,
	}
}

func (w *FlashNextWeights) UserPrompt(text string) ([]int, error) {
	if w.file == nil || text == "" {
		return nil, errors.New("closed Flash-Next weights or empty prompt")
	}
	return w.file.userPromptNoThinking(text)
}

func (w *FlashNextWeights) Decode(ids []int) string { return w.file.Decode(ids) }

func (s *FlashNextSession) mix(name string, res vector) (vector, vector) {
	q := s.seq
	x := groupedWidth(res, q.values(name+"_norm"), flashWidth)
	var inject compute.PackedMatrix
	if name != "output_hc" {
		inject = q.matrix(name + "_inject")
	}
	out := make(vector, flashWidth+inject.Rows)
	if q.err == nil {
		q.err = s.gpu.FlashNextMix(q.matrix(name+"_down"), q.matrix(name+"_up"), inject, x, out)
	}
	return out[:flashWidth], out[flashWidth:]
}

// Next consumes a nonempty prompt or continuation. Until sparse block
// selection is enabled, reject sequences beyond the all-visible window.
func (s *FlashNextSession) Next(reset bool, ids []int) (int, error) {
	q := s.seq
	if s.w.file == nil || len(ids) == 0 {
		return 0, errors.New("closed Flash-Next weights or empty input")
	}
	pos := q.pos
	if reset {
		pos = 0
	}
	if len(ids) > compute.QwenDenseContext-pos {
		return 0, errors.New("Flash-Next dense context exceeded")
	}
	for _, id := range ids {
		if id < 0 || id >= len(s.w.file.tokens) {
			return 0, fmt.Errorf("invalid token %d", id)
		}
	}
	if reset || q.pos == 0 && q.err == nil {
		q.pos, q.err = 0, nil
		q.prev = [2]uint64{248044, 248044}
		clear(q.pleHistory)
		for i := range s.attn {
			a := &s.attn[i]
			a.k, a.v = a.k[:0], a.v[:0]
		}
	}
	if q.err != nil {
		return 0, q.err
	}
	var res vector
	for _, id := range ids {
		res = s.step(id)
		if q.err != nil {
			return 0, q.err
		}
		q.pos++
	}
	x, _ := s.mix("output_hc", res)
	if q.err != nil {
		return 0, q.err
	}
	return s.gpu.Greedy(q.matrix("output"), x)
}

func (s *FlashNextSession) step(id int) vector {
	q := s.seq
	res := make(vector, streams*flashWidth)
	emb := q.tensors["token_embd.weight"].row(id)
	for i := range streams {
		copy(res[i*flashWidth:], emb)
	}
	y := make(vector, flashWidth)
	for i, g := range s.gdn {
		p := fmt.Sprintf("blk.%d.", i)
		if i == 1 {
			q.pleWidth([]int{id}, res, nil, flashWidth)
		}
		x, inject := s.mix(p+"hc_attn", res)
		if q.err != nil {
			return nil
		}
		if g != nil {
			q.err = g(q.pos == 0, x, y)
		} else {
			y = q.hostAttention(p, &s.attn[i/4], x, q.values(p+"attn_q_norm"), q.values(p+"attn_k_norm"), 1, 24)
		}
		if q.err != nil {
			return nil
		}
		combineWidth(res, y, inject, flashWidth)
		x, inject = s.mix(p+"hc_ffn", res)
		if q.err != nil {
			return nil
		}
		q.err = s.gpu.FlashNextMoE(q.expertWeights(p), q.matrix(p+"ffn_gate_inp"), x, y)
		if q.err != nil {
			return nil
		}
		combineWidth(res, y, inject, flashWidth)
	}
	return res
}
