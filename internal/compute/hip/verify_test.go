//go:build hip && linux && amd64

package hip

import "testing"

func TestVerifyStateSlots(t *testing.T) {
	// 用四个互不重叠的假地址测试连续回滚，避免依赖设备和真实权重。
	p := &Packed{state: checkpointBytes, checkpoint: 2 * checkpointBytes}
	for i := range p.snapshots {
		p.snapshots[i] = p.checkpoint + uintptr(i)*checkpointBytes
	}
	for _, step := range [][2]int{{4, 1}, {4, 3}, {3, 2}, {2, 1}, {3, 3}, {4, 2}, {4, 4}} {
		rows, keep := step[0], step[1]
		if err := p.BeginVerify(rows); err != nil {
			t.Fatal(err)
		}
		if p.BeginVerify(2) == nil {
			t.Fatal("nested verification")
		}
		const offset = 30*stateBytes + 29*historyBytes
		before := p.state
		dst := p.snapshotRows(uint32(rows), offset)
		slots := map[uintptr]bool{before: true}
		for i, slot := range p.snapshots {
			if slots[slot] || slot < checkpointBytes || slot > 4*checkpointBytes {
				t.Fatalf("invalid slot %d", slot)
			}
			slots[slot] = true
			if i < rows-1 && dst[i] != slot+offset || i >= rows-1 && dst[i] != 0 {
				t.Fatalf("invalid destination %v", dst)
			}
		}
		want := before
		if keep < rows {
			want = p.snapshots[keep-1]
		}
		if err := p.EndVerify(keep); err != nil || p.state != want {
			t.Fatalf("step=%v active=%d want=%d err=%v", step, p.state, want, err)
		}
		if p.snapshotRows(uint32(rows), offset) != [3]uintptr{} {
			t.Fatal("snapshot outside verification")
		}
	}
}
