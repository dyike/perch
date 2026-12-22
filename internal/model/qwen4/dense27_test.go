package qwen4

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

func TestDense27Quant(t *testing.T) {
	// Scale 1.0, two blocks. Exercise both halves of the scale bytes, the
	// sign mask, and the last group of a block without loading the checkpoint.
	for _, kind := range []int{q3k, iq4xs, iq4} {
		stride := rowBytes(kind, 256)
		b := make([]byte, 2*stride)
		var expected map[int]float32
		switch kind {
		case q3k:
			binary.LittleEndian.PutUint16(b[108:], 0x3c00)
			b[0] = 1
			b[32] = 3
			b[96] = 1
			b[104] = 2
			b[103] = 0xf0
			b[107] = 0xc0
			b[95] = 0x80
			expected = map[int]float32{0: 3, 1: -4, 16: 128, 255: -62}
		case iq4xs:
			binary.LittleEndian.PutUint16(b, 0x3c00)
			b[2], b[3] = 2, 0xc0
			b[4], b[7] = 1, 0xf0
			b[8], b[135] = 0xf0, 0x87
			expected = map[int]float32{0: -127, 16: 113, 32: 4064, 239: -310, 255: 31}
		case iq4:
			binary.LittleEndian.PutUint16(b, 0x3c00)
			b[2] = 0xf0
			expected = map[int]float32{0: -127, 16: 113, 32: 0}
		}
		out := make([]float32, 512)
		unpack(kind, b, out)
		for i, want := range expected {
			if out[i] != want {
				t.Errorf("kind %d column %d got %g want %g", kind, i, out[i], want)
			}
		}
		for _, v := range out[256:] {
			if v != 0 {
				t.Fatal("nonzero second block", kind)
			}
		}
	}
}

func TestDense27InvalidFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "short.gguf")
	if err := os.WriteFile(path, []byte("GGUF"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenDense27(path); err == nil {
		t.Fatal("accepted truncated checkpoint")
	}
}
