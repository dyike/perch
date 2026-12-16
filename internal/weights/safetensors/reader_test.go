package safetensors

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func fixture(t *testing.T, header string, data []byte) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "test.safetensors")
	b := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	b = append(b, header...)
	if err := os.WriteFile(path, append(b, data...), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestBF16(t *testing.T) {
	path := fixture(t, `{"z":{"dtype":"BF16","shape":[2,2],"data_offsets":[2,10]},"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}`, []byte{0, 0, 0x80, 0x3f, 0, 0xc0, 0, 0x3f, 0, 0x80})
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	v, err := f.Read("z", 2, 2)
	if err != nil || !slices.Equal(v, []float32{1, -2, 0.5, 0}) || !math.Signbit(float64(v[3])) {
		t.Fatalf("decode %v: %v", v, err)
	}
	row, err := f.Row("z", 1, 2, 2)
	if err != nil || !slices.Equal(row, v[2:]) {
		t.Fatalf("row %v: %v", row, err)
	}
	if _, err := f.Read("z", 4); err == nil {
		t.Error("wrong rank accepted")
	}
	if _, err := f.Read("missing", 1); err == nil {
		t.Error("missing weight accepted")
	}
	for _, i := range []int{-1, 2} {
		if _, err := f.Row("z", i, 2, 2); err == nil {
			t.Errorf("accepted row %d", i)
		}
	}
}

func TestInvalidFiles(t *testing.T) {
	const x = `{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}`
	for name, h := range map[string]string{
		"empty":       "",
		"truncated":   `{"x":`,
		"duplicate":   `{"x":` + x + `,"x":` + x + `}`,
		"overlap":     `{"x":` + x + `,"y":` + x + `}`,
		"gap":         `{"x":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]}}`,
		"bad range":   `{"x":{"dtype":"BF16","shape":[2],"data_offsets":[0,5]}}`,
		"overflow":    `{"x":{"dtype":"BF16","shape":[2,9223372036854775807],"data_offsets":[0,4]}}`,
		"unsupported": `{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}`,
		"unused":      `{"x":` + x + `}`,
	} {
		t.Run(name, func(t *testing.T) {
			if f, err := Open(fixture(t, h, make([]byte, 4))); err == nil {
				f.Close()
				t.Fatalf("accepted %s", h)
			}
		})
	}
}
