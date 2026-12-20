package qwen4

import (
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"
)

type prefixChunk struct {
	End uint32
	ID  [16]byte
}

func (c prefixChunk) name() string { return fmt.Sprintf("%x.kv", c.ID) }

type prefixHeader struct {
	Magic  [8]byte
	Tokens uint32
	Count  uint32
	Key    [32]byte
}

var prefixMagic = [8]byte{'P', 'E', 'R', 'C', 'H', 'K', 'V', 2}
var prefixCRC = crc32.MakeTable(crc32.Castagnoli)
var errPrefixBudget = errors.New("prefix exceeds SSD budget")
var errPrefixCorrupt = errors.New("invalid prefix checksum or length")

// Bound an individual transaction as well as the committed cache. A failed
// write must leave previously committed sessions available.
type budgetWriter struct {
	dst       io.Writer
	remaining int64
}

func (w *budgetWriter) Write(p []byte) (int, error) {
	if int64(len(p)) > w.remaining {
		return 0, errPrefixBudget
	}
	n, err := w.dst.Write(p)
	w.remaining -= int64(n)
	return n, err
}

const maxChunks = MaxContext/4096 + 2

type prefixRecord struct {
	prefixHeader
	chunks   []prefixChunk
	modified time.Time
	size     int64
}

func (r prefixRecord) name() string { return fmt.Sprintf("%x.state", r.Key) }

func readRecord(src io.Reader) (r prefixRecord, err error) {
	if err = binary.Read(src, binary.LittleEndian, &r.prefixHeader); err != nil {
		return
	}
	if r.Magic != prefixMagic || r.Tokens < 2 || r.Tokens > MaxContext || r.Count == 0 || r.Count > maxChunks {
		return r, errors.New("invalid prefix header")
	}
	r.chunks = make([]prefixChunk, r.Count)
	if err = binary.Read(src, binary.LittleEndian, r.chunks); err != nil {
		return
	}
	var prev uint32
	for _, c := range r.chunks {
		if c.End <= prev || c.End > r.Tokens {
			return r, errors.New("invalid prefix chunk order")
		}
		prev = c.End
	}
	if prev != r.Tokens {
		return r, errors.New("incomplete prefix chain")
	}
	return
}

// The .state file is the commit point. A crash before its rename leaves at
// most an unreferenced KV chunk and a temporary file, reclaimed on the next scan.
func writeChecked(path string, limit int64, write func(io.Writer) error) (int64, error) {
	f, err := os.CreateTemp(filepath.Dir(path), ".pending-")
	if err != nil {
		return 0, err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	crc := crc32.New(prefixCRC)
	if err = write(&budgetWriter{dst: io.MultiWriter(f, crc), remaining: limit - 4}); err != nil {
		return 0, err
	}
	if err = binary.Write(f, binary.LittleEndian, crc.Sum32()); err != nil {
		return 0, err
	}
	info, err := f.Stat()
	if err != nil {
		return 0, err
	}
	if err = f.Sync(); err != nil {
		return 0, err
	}
	if err = f.Close(); err != nil {
		return 0, err
	}
	return info.Size(), os.Rename(f.Name(), path)
}

func readChecked(path string, read func(io.Reader) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	crc := crc32.New(prefixCRC)
	if err = read(io.TeeReader(f, crc)); err != nil {
		return err
	}
	var want uint32
	if err = binary.Read(f, binary.LittleEndian, &want); err != nil {
		return err
	}
	if want != crc.Sum32() {
		return errPrefixCorrupt
	}
	if _, err = f.Read(make([]byte, 1)); err != io.EOF {
		return errPrefixCorrupt
	}
	return nil
}

type catalog struct {
	dir     string
	records []prefixRecord
	sizes   map[string]int64
	refs    map[string]int
	total   int64
}

func ownedFile(name, suffix string, n int) bool {
	return len(name) == n+len(suffix) && strings.HasSuffix(name, suffix) && strings.Trim(name[:n], "0123456789abcdef") == ""
}

// Callers hold the directory lock. Rebuild references from committed records
// so a shared block survives until the last branch using it is evicted.
func scanPrefixes(dir string) (*catalog, error) {
	files, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	d := &catalog{dir: dir, sizes: map[string]int64{}, refs: map[string]int{}}
	for _, e := range files {
		if !e.Type().IsRegular() {
			continue
		}
		name := e.Name()
		path := filepath.Join(dir, name)
		if strings.HasPrefix(name, ".pending-") {
			if err := os.Remove(path); err != nil {
				return nil, err
			}
			continue
		}
		kv := ownedFile(name, ".kv", 32)
		if !kv && !ownedFile(name, ".state", 64) {
			continue
		}
		info, err := e.Info()
		if err != nil {
			return nil, err
		}
		if kv {
			d.sizes[name] = info.Size()
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		rec, err := readRecord(f)
		f.Close()
		if err != nil || rec.name() != name {
			if err := os.Remove(path); err != nil {
				return nil, err
			}
			continue
		}
		rec.size, rec.modified = info.Size(), info.ModTime()
		d.records = append(d.records, rec)
	}
	valid := d.records[:0]
	for _, r := range d.records {
		complete := true
		for _, c := range r.chunks {
			if d.sizes[c.name()] == 0 {
				complete = false
				break
			}
		}
		if !complete {
			if err := os.Remove(filepath.Join(dir, r.name())); err != nil {
				return nil, err
			}
			continue
		}
		valid = append(valid, r)
		d.total += r.size
		for _, c := range r.chunks {
			d.refs[c.name()]++
		}
	}
	d.records = valid
	for name, size := range d.sizes {
		if d.refs[name] == 0 {
			if err := os.Remove(filepath.Join(dir, name)); err != nil {
				return nil, err
			}
			delete(d.sizes, name)
		} else {
			d.total += size
		}
	}
	return d, nil
}

func (d *catalog) trim(limit int64) error {
	slices.SortFunc(d.records, func(a, b prefixRecord) int { return a.modified.Compare(b.modified) })
	for _, r := range d.records {
		if d.total <= limit {
			break
		}
		if err := os.Remove(filepath.Join(d.dir, r.name())); err != nil {
			return err
		}
		d.total -= r.size
		for _, c := range r.chunks {
			name := c.name()
			d.refs[name]--
			if d.refs[name] == 0 {
				if err := os.Remove(filepath.Join(d.dir, name)); err != nil {
					return err
				}
				d.total -= d.sizes[name]
			}
		}
	}
	return nil
}

func (m *Model) savePrefix(ids []int, s *session) error {
	dev := m.gpu.(prefixDevice)
	if len(ids) < 2 || s.pos != len(ids) || len(s.pleHistory) != 9*wide || len(s.rows) < wide || m.MTP && (s.draft == nil || s.draft.pos != s.pos-1) {
		return errors.New("invalid prefix snapshot")
	}
	lock, err := lockPrefixDir(m.ssdPath)
	if err != nil {
		return err
	}
	defer lock.Close()
	d, err := scanPrefixes(m.ssdPath)
	if err != nil {
		return err
	}
	// Another process may have evicted a parent since this session was loaded.
	// Fall back to exporting the missing suffix from the still-live GPU banks.
	var used int64
	var start int
	var chunks []prefixChunk
	for _, c := range s.chunks {
		size := d.sizes[c.name()]
		if size == 0 || int(c.End) >= s.pos || len(chunks) >= maxChunks-1 {
			break
		}
		chunks = append(chunks, c)
		used += size
		start = int(c.End)
	}
	part := prefixChunk{End: uint32(s.pos)}
	if _, err = rand.Read(part.ID[:]); err != nil {
		return err
	}
	path := filepath.Join(m.ssdPath, part.name())
	added, err := writeChecked(path, m.ssdLimit-used, func(w io.Writer) error { return dev.PrefixState(start, s.pos, s.pos, m.MTP, nil, w) })
	if err != nil {
		return err
	}
	chunks = append(chunks, part)
	rec := prefixRecord{prefixHeader: prefixHeader{prefixMagic, uint32(s.pos), uint32(len(chunks)), m.prefixKey(ids, dev)}, chunks: chunks}
	_, err = writeChecked(filepath.Join(m.ssdPath, rec.name()), m.ssdLimit-used-added, func(w io.Writer) error {
		for _, v := range []any{rec.prefixHeader, chunks, s.prev, s.pleHistory, s.rows[len(s.rows)-wide:]} {
			if err := binary.Write(w, binary.LittleEndian, v); err != nil {
				return err
			}
		}
		return dev.PrefixState(s.pos, s.pos, s.pos, m.MTP, nil, w)
	})
	if err != nil {
		os.Remove(path)
		return err
	}
	s.chunks = chunks
	d, err = scanPrefixes(m.ssdPath)
	if err != nil {
		return err
	}
	return d.trim(m.ssdLimit)
}

// SSDUsage counts each shared KV file once, irrespective of how many
// checkpoints refer to it.
func (m *Model) SSDUsage() (bytes int64, checkpoints, blocks int, err error) {
	lock, err := lockPrefixDir(m.ssdPath)
	if err != nil {
		return 0, 0, 0, err
	}
	defer lock.Close()
	d, err := scanPrefixes(m.ssdPath)
	if err != nil {
		return 0, 0, 0, err
	}
	return d.total, len(d.records), len(d.sizes), nil
}
