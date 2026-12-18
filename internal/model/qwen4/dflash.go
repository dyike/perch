package qwen4

import (
	"errors"
	"fmt"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// DFlash2 用主模型五层的注意力输入训练。只允许与已核对的 Qwen4 草稿文件配套。
type flashDevice interface {
	PrepareFlash(map[string]compute.PackedMatrix) error
	CaptureFlash(layer, n int) error
	CommitFlash(pos, n int) error
	ProposeFlash(pos, id, n int, embedding, mask []float32) ([]int, []float32, error)
}

type flashDraft struct {
	gpu  flashDevice
	mask []float32
}

func (m *Model) EnableDFlash(path string) error {
	g, ok := m.gpu.(flashDevice)
	if !ok || m.flash != nil || !m.MTP || !m.DeviceDecode || m.decoder != nil || m.MTPDepth != 0 || m.SplitDelta || m.SplitMix || m.SplitMoE || m.HostMix || !m.gpu.DevicePrefill() {
		return errors.New("DFlash2 requires fused GPU verification and automatic draft depth")
	}
	aux := &Model{tensors: make(map[string]*tensor)}
	if err := aux.mapFile(path, 240356608, 10950912, "24aa5c22c37798ac16239e499b32c000ac2b386aa2231c1b7ecc245dee336571"); err != nil {
		aux.Close()
		return fmt.Errorf("DFlash2 GGUF: %w", err)
	}
	m.files = append(m.files, aux.files...)
	weights := make(map[string]compute.PackedMatrix)
	for name, t := range aux.tensors {
		weights[name] = compute.PackedMatrix{Data: t.data, Kind: t.kind, Rows: t.rows * t.experts, Cols: t.cols}
	}
	weights["target"] = m.matrix("output")
	if err := g.PrepareFlash(weights); err != nil {
		return err
	}
	m.ClearPrefix()
	m.flash = &flashDraft{g, m.tensors["token_embd.weight"].row(248077)}
	return nil
}

// 只有主干确认的连续前缀可以发出。草稿层用绝对位置写入，回滚后覆盖未确认的尾部。
func (s *session) flashStep(id, remaining int, r *Result) (vector, error) {
	start := time.Now()
	ids, probs, err := s.flash.gpu.ProposeFlash(s.pos, id, min(remaining-1, 7), s.tensors["token_embd.weight"].row(id), s.flash.mask)
	if err != nil {
		return nil, err
	}
	chain := []int{id}
	for i, c := range ids {
		if c < 0 || c >= len(s.tokens) {
			return nil, fmt.Errorf("bad DFlash2 token %d", c)
		}
		if c == 248044 || c == 248046 {
			break
		}
		chain = append(chain, c)
		if probs[i] < .5 {
			break
		}
	}
	r.Draft += len(ids)
	r.Skipped += len(ids) + 1 - len(chain)
	r.DraftTime += time.Since(start)
	if len(chain) == 1 {
		return s.hidden(id), s.err
	}
	return s.verify(chain, r)
}
