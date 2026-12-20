package qwen4

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

// Exercise file publication and validation without a GPU. The HIP integration
// test separately compares the generated token stream after a restore.
type prefixStub struct {
	Accelerator
	format string
	data   []byte
	fail   bool
}

func (*prefixStub) DevicePrefill() bool    { return true }
func (p *prefixStub) PrefixFormat() string { return p.format }
func (p *prefixStub) PrefixState(_, _, _ int, _ bool, r io.Reader, w io.Writer) error {
	if r != nil {
		_, err := io.ReadFull(r, p.data)
		return err
	}
	if p.fail {
		return errors.New("test write failure")
	}
	_, err := w.Write(p.data)
	return err
}

func TestPrefixFile(t *testing.T) {
	gpu := &prefixStub{format: "half", data: []byte("kv state")}
	m := &Model{gpu: gpu, artifact: "checkpoint A", DeviceDecode: true, ReusePrefix: true, MTP: true}
	if err := m.EnableSSDCache(t.TempDir(), 0); err != nil {
		t.Fatal(err)
	}
	ids := []int{42, 4, 23, 4, 5}
	s := &session{Model: m, pos: len(ids), prev: [2]uint64{5, 4}, draft: &session{pos: len(ids) - 1}, rows: make(vector, 2*wide), pleHistory: make(vector, 9*wide)}
	s.rows[wide] = 17
	s.pleHistory[15] = -9
	if err := m.savePrefix(ids, s); err != nil {
		t.Fatal(err)
	}
	file := filepath.Join(m.ssdPath, fmt.Sprintf("%x.state", m.prefixKey(ids, gpu)))
	info, err := os.Stat(file)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm()&0077 != 0 {
		t.Fatal("snapshot readable by other users")
	}
	gpu.fail = true
	if err := m.savePrefix(ids, s); err == nil {
		t.Fatal("failed write reported success")
	}
	if files, err := os.ReadDir(m.ssdPath); err != nil || len(files) != 2 {
		t.Fatal(files, err)
	}
	clear(gpu.data)
	for _, input := range [][]int{ids, append(slices.Clone(ids), 7)} {
		if hit, err := m.loadPrefix(input, 0); err != nil || !hit {
			t.Fatal(hit, err)
		}
		r := m.cached
		if !slices.Equal(m.prefix, ids) || r.pos != s.pos || r.draft.pos != s.draft.pos || r.prev != s.prev || !slices.Equal(r.pleHistory, s.pleHistory) || !slices.Equal(r.rows, s.rows[wide:]) || string(gpu.data) != "kv state" {
			t.Fatal("incorrect restored state")
		}
	}
	saved := m.cached
	miss := func(input []int) {
		t.Helper()
		if hit, err := m.loadPrefix(input, 0); err != nil || hit || m.cached != saved {
			t.Fatal("miss destroyed current session", hit, err)
		}
	}
	miss(ids[:3])
	miss([]int{42, 4, 23, 5, 5})
	gpu.format = "float"
	miss(ids)
	gpu.format = "half"
	m.artifact = "checkpoint B"
	miss(ids)
	m.artifact = "checkpoint A"
	m.MTP = false
	miss(ids)
	m.MTP = true
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	corrupt := bytes.Clone(data)
	corrupt[len(data)-5] ^= 1
	for _, bad := range [][]byte{corrupt, data[:len(data)-2], append(data, 0)} {
		if err := os.WriteFile(file, bad, 0600); err != nil {
			t.Fatal(err)
		}
		if hit, err := m.loadPrefix(ids, 0); err == nil || hit || m.cached != nil || m.prefix != nil {
			t.Fatal("published corrupt state", hit, err)
		}
	}
}

// Branches A and B share the first block. Touch A, evict B, then evict
// the private state of the common parent. A must remain independently usable.
func TestPrefixEviction(t *testing.T) {
	gpu := &prefixStub{format: "half", data: []byte("kv state")}
	m := &Model{gpu: gpu, artifact: "checkpoint", DeviceDecode: true, ReusePrefix: true}
	dir := t.TempDir()
	if err := m.EnableSSDCache(dir, 0); err != nil {
		t.Fatal(err)
	}
	save := func(ids []int, parent []prefixChunk) []prefixChunk {
		t.Helper()
		s := &session{Model: m, pos: len(ids), rows: make(vector, wide), pleHistory: make(vector, 9*wide), chunks: parent}
		if err := m.savePrefix(ids, s); err != nil {
			t.Fatal(err)
		}
		return s.chunks
	}
	scan := func() *catalog {
		d, err := scanPrefixes(m.ssdPath)
		if err != nil {
			t.Fatal(err)
		}
		return d
	}
	root := []int{1, 2, 3, 4}
	a, b := []int{1, 2, 3, 4, 5, 6}, []int{1, 2, 3, 4, 9, 8}
	shared := save(root, nil)
	ac := save(a, shared)
	bc := save(b, shared)
	d := scan()
	if len(d.records) != 3 || len(d.sizes) != 3 || d.refs[shared[0].name()] != 3 || ac[1].ID == bc[1].ID {
		t.Fatal("shared reference accounting", d)
	}
	age := func(ids []int, sec int64) {
		path := filepath.Join(m.ssdPath, fmt.Sprintf("%x.state", m.prefixKey(ids, gpu)))
		stamp := time.Unix(sec, 0)
		if err := os.Chtimes(path, stamp, stamp); err != nil {
			t.Fatal(err)
		}
	}
	age(a, 1)
	age(b, 2)
	age(root, 3)
	expect := func(prompt, matched []int) {
		t.Helper()
		m.ClearPrefix()
		ok, err := m.loadPrefix(prompt, 0)
		if err != nil || ok != (len(matched) > 0) || !slices.Equal(m.prefix, matched) {
			t.Fatalf("matched %v want %v: %v", m.prefix, matched, err)
		}
	}
	expect(a, a)
	trim := func() {
		limit := scan().total - 1
		if err := m.ConfigureSSDCache(dir, 0, limit); err != nil {
			t.Fatal(err)
		}
		if scan().total > limit {
			t.Fatal("cache limit exceeded")
		}
	}
	trim()
	d = scan()
	if len(d.records) != 2 || len(d.sizes) != 2 || d.refs[shared[0].name()] != 2 || d.sizes[bc[1].name()] != 0 {
		t.Fatal("incorrect first eviction", d)
	}
	expect(b, root)
	expect(a, a)
	age(root, 1)
	trim()
	expect(b, nil)
	expect(a, a)
	if len(scan().sizes) != 2 {
		t.Fatal("evicted referenced KV")
	}
	if err := m.ConfigureSSDCache(dir, 0, 1); err != nil {
		t.Fatal(err)
	}
	if scan().total != 0 {
		t.Fatal("unreferenced KV leaked")
	}
	s := &session{Model: m, pos: len(a), rows: make(vector, wide), pleHistory: make(vector, 9*wide)}
	if err := m.savePrefix(a, s); err == nil || scan().total != 0 {
		t.Fatal("oversized snapshot published")
	}
}

func TestPrefixFallback(t *testing.T) {
	gpu := &prefixStub{format: "half", data: []byte("state")}
	m := &Model{gpu: gpu, DeviceDecode: true, ReusePrefix: true}
	if err := m.EnableSSDCache(t.TempDir(), 0); err != nil {
		t.Fatal(err)
	}
	ids := []int{3, 4, 5, 6, 7, 8, 9}
	s := &session{Model: m, rows: make(vector, wide), pleHistory: make(vector, 9*wide)}
	for _, end := range []int{3, 5, 7} {
		s.pos = end
		if err := m.savePrefix(ids[:end], s); err != nil {
			t.Fatal(err)
		}
	}
	// A missing final block and a CRC failure in the middle must not
	// destroy the common prefix. Files outside the reserved names survive.
	sentinel := filepath.Join(m.ssdPath, "notes.txt")
	if err := os.WriteFile(sentinel, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(m.ssdPath, s.chunks[2].name())); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(m.ssdPath, s.chunks[1].name()), []byte("wrongXXXX"), 0600); err != nil {
		t.Fatal(err)
	}
	hit, warning := m.loadPrefix(ids, 0)
	if !hit || warning == nil || !slices.Equal(m.prefix, ids[:3]) || string(gpu.data) != "state" {
		t.Fatal("fallback", hit, warning, m.prefix)
	}
	d, err := scanPrefixes(m.ssdPath)
	if err != nil || len(d.sizes) != 1 || len(d.records) != 1 {
		t.Fatal("damaged chain retained", err)
	}
	if _, err := os.Stat(sentinel); err != nil {
		t.Fatal(err)
	}
}
