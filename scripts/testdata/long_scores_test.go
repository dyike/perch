//go:build hip && linux && amd64

package qwen4

import "testing"

// 单独注入，旧版短输入对照不依赖 16K 上下文接口。
func TestLongRevisionScores(t *testing.T) {
	sizes := []int{512, 1023, 1024, 1025, 4096}
	revisionScores(t, sizes, func(m *Model) error {
		m.DeviceDecode = true
		if err := m.configureIndex(sizes[len(sizes)-1] + 1); err != nil {
			return err
		}
		return m.PrepareMixed()
	})
}
