package qwen4

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

type stepDecoder interface {
	PrepareDecode(embedding, ple []byte, mult, mod, offset []uint64, angles []float32) error
	DecodeStep(id, pos int, prev [2]uint64, initial []float32, record func() error) (int, error)
	DecodeHistory(dst []float32)
	FinishDecode(output compute.PackedMatrix) error
}

// EnableDecodeGraph 在专家池和映射区准备好后调用。图只覆盖逐位置贪心解码。
func (m *Model) EnableDecodeGraph() error {
	gpu, ok := m.gpu.(stepDecoder)
	if !ok || !m.DeviceDecode || m.MTP || m.SplitRouter || m.HostMix || m.SplitMix || m.SplitMoE || m.SplitDelta || m.ReadLogits {
		return fmt.Errorf("decode graph requires ordinary fused device decode")
	}
	if err := gpu.PrepareDecode(m.tensors["token_embd.weight"].data, m.tensors["per_layer_token_embd.weight"].data, m.mult, m.mod, m.offset, ropeTable(compute.QwenDenseContext)[:compute.QwenDenseContext*64]); err != nil {
		return err
	}
	m.decoder = gpu
	return nil
}

// 用独立的会话描述图的固定形状。输入 ID、绝对位置与 PLE 历史由设备动态读取。
func (m *Model) recordDecode() error {
	s := &session{Model: m, pos: 1, recording: true}
	res := s.trunk(0)
	if s.err != nil {
		return s.err
	}
	b := &compute.ResidualBatch{Source: compute.ExpertDelta, Delta: make(vector, width), Scale: make(vector, streams)}
	s.mixRoute("output_hc", res, compute.PackedMatrix{}, b, false)
	if s.err != nil {
		return s.err
	}
	return m.decoder.FinishDecode(s.matrix("output"))
}
