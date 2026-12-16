// Package safetensors reads dense BF16 weights from a single Safetensors file.
package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"sort"
)

type tensor struct {
	DType   string  `json:"dtype"`
	Shape   []int   `json:"shape"`
	Offsets []int64 `json:"data_offsets"`
}

type File struct {
	f       *os.File
	base    int64
	tensors map[string]tensor
}

func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	r := &File{f: f, tensors: make(map[string]tensor)}
	if err := r.index(); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return r, nil
}

func (r *File) Close() error { return r.f.Close() }

func (r *File) index() error {
	stat, err := r.f.Stat()
	if err != nil {
		return err
	}
	var n uint64
	if err := binary.Read(r.f, binary.LittleEndian, &n); err != nil {
		return err
	}
	if n == 0 || n > 100_000_000 || int64(n) > stat.Size()-8 {
		return fmt.Errorf("invalid header size %d", n)
	}
	r.base = 8 + int64(n)
	dataSize := stat.Size() - r.base
	header := make([]byte, n)
	if _, err := io.ReadFull(r.f, header); err != nil {
		return err
	}
	if header[0] != '{' || !json.Valid(header) {
		return fmt.Errorf("invalid safetensors header")
	}
	decoder := json.NewDecoder(bytes.NewReader(header))
	if _, err := decoder.Token(); err != nil {
		return err
	}
	var spans [][2]int64
	seen := make(map[string]bool)
	for decoder.More() {
		token, err := decoder.Token()
		if err != nil {
			return err
		}
		name := token.(string)
		if seen[name] {
			return fmt.Errorf("duplicate key %q", name)
		}
		seen[name] = true
		if name == "__metadata__" {
			var metadata map[string]string
			if err := decoder.Decode(&metadata); err != nil {
				return err
			}
			continue
		}
		var t tensor
		if err := decoder.Decode(&t); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if t.DType != "BF16" {
			return fmt.Errorf("%s: expected BF16, got %q", name, t.DType)
		}
		if len(t.Offsets) != 2 || t.Shape == nil {
			return fmt.Errorf("%s: missing shape or invalid offsets", name)
		}
		begin, end := t.Offsets[0], t.Offsets[1]
		size := int64(2)
		for _, dim := range t.Shape {
			if dim <= 0 || int64(dim) > dataSize/size {
				return fmt.Errorf("%s: invalid or unsupported shape %v", name, t.Shape)
			}
			size *= int64(dim)
		}
		if begin < 0 || end > dataSize || end < begin || end-begin != size {
			return fmt.Errorf("%s: invalid data range %v for shape %v", name, t.Offsets, t.Shape)
		}
		spans = append(spans, [2]int64{begin, end})
		r.tensors[name] = t
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i][0] < spans[j][0] })
	var pos int64
	for _, s := range spans {
		if s[0] != pos {
			return fmt.Errorf("gap or overlap at byte %d", pos)
		}
		pos = s[1]
	}
	if pos != dataSize {
		return fmt.Errorf("unindexed tensor data at byte %d", pos)
	}
	return nil
}

// Read checks the expected shape before allocating the destination.
func (r *File) Read(name string, shape ...int) ([]float32, error) {
	return r.read(name, shape, -1)
}

// Row skips the rest of the embedding table.
func (r *File) Row(name string, row, rows, cols int) ([]float32, error) {
	if row < 0 || row >= rows {
		return nil, fmt.Errorf("%s: row %d outside [0,%d)", name, row, rows)
	}
	return r.read(name, []int{rows, cols}, row)
}

func (r *File) read(name string, shape []int, row int) ([]float32, error) {
	t, ok := r.tensors[name]
	if !ok {
		return nil, fmt.Errorf("missing tensor %q", name)
	}
	if !slices.Equal(t.Shape, shape) {
		return nil, fmt.Errorf("%s: shape %v, want %v", name, t.Shape, shape)
	}
	offset := r.base + t.Offsets[0]
	count := (t.Offsets[1] - t.Offsets[0]) / 2
	if row >= 0 {
		count = int64(shape[1])
		offset += int64(row) * count * 2
	}
	if count > math.MaxInt/4 {
		return nil, fmt.Errorf("%s: too large for host", name)
	}
	dst := make([]float32, int(count))
	buf := make([]byte, min(64<<10, len(dst)*2))
	for start := 0; start < len(dst); {
		n := min(len(buf)/2, len(dst)-start)
		if _, err := r.f.ReadAt(buf[:2*n], offset); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		for i := range n {
			// BF16 stores the high 16 bits of an IEEE 754 float32.
			dst[start+i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[i*2:])) << 16)
		}
		start += n
		offset += int64(2 * n)
	}
	return dst, nil
}
