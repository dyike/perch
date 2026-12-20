package qwen4

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"hash"
	"io"
	"os"
	"path/filepath"
	"slices"
	"time"
)

type prefixDevice interface {
	PrefixFormat() string
	PrefixState(from, end, total int, mtp bool, src io.Reader, dst io.Writer) error
}

const DefaultSSDLimit int64 = 100 << 30

func (m *Model) EnableSSDCache(dir string, tokens int) error {
	return m.ConfigureSSDCache(dir, tokens, DefaultSSDLimit)
}

// ConfigureSSDCache uses automatic checkpoints unless tokens pins one boundary.
func (m *Model) ConfigureSSDCache(dir string, tokens int, limit int64) error {
	if tokens < 0 || tokens == 1 || tokens > MaxContext || limit <= 0 {
		return errors.New("invalid SSD prefix length or capacity")
	}
	if _, ok := m.gpu.(prefixDevice); !ok || dir == "" || !m.ReusePrefix || !m.DeviceDecode || !m.gpu.DevicePrefill() ||
		m.decoder != nil || m.flash != nil || m.SplitMix || m.HostMix || m.SplitMoE || m.SplitDelta || m.SerialPrefill {
		return errors.New("SSD cache requires single-session device prefill, device decode and prefix reuse")
	}
	path := filepath.Join(dir, "perch-v2")
	if err := os.MkdirAll(path, 0700); err != nil {
		return err
	}
	lock, err := lockPrefixDir(path)
	if err != nil {
		return err
	}
	defer lock.Close()
	d, err := scanPrefixes(path)
	if err != nil {
		return err
	}
	if err = d.trim(limit); err != nil {
		return err
	}
	m.ssdTokens, m.ssdPath, m.ssdLimit = tokens, path, limit
	return nil
}

func (m *Model) prefixHash(dev prefixDevice) hash.Hash {
	h := sha256.New()
	fmt.Fprintf(h, "%s/%s/mtp=%t/batch=%d/", m.artifact, dev.PrefixFormat(), m.MTP, m.PrefillBatch)
	return h
}

func extendHash(h hash.Hash, ids []int) [32]byte {
	buf := make([]byte, len(ids)*4)
	for i, id := range ids {
		binary.LittleEndian.PutUint32(buf[i*4:], uint32(id))
	}
	h.Write(buf)
	return [32]byte(h.Sum(nil))
}

func (m *Model) prefixKey(ids []int, dev prefixDevice) [32]byte {
	return extendHash(m.prefixHash(dev), ids)
}

func (m *Model) loadPrefix(prompt []int, after int) (bool, error) {
	lock, err := lockPrefixDir(m.ssdPath)
	if err != nil {
		return false, err
	}
	defer lock.Close()
	d, err := scanPrefixes(m.ssdPath)
	if err != nil {
		return false, err
	}
	// Hash each token once, taking a digest at each candidate length.
	slices.SortFunc(d.records, func(a, b prefixRecord) int { return int(a.Tokens) - int(b.Tokens) })
	dev := m.gpu.(prefixDevice)
	h := m.prefixHash(dev)
	var key [32]byte
	var matches []prefixRecord
	prev := 0
	for _, r := range d.records {
		n := int(r.Tokens)
		if n > len(prompt) {
			break
		}
		if n <= after || m.ssdTokens > 0 && n != m.ssdTokens {
			continue
		}
		if n > prev {
			key = extendHash(h, prompt[prev:n])
			prev = n
		}
		if key == r.Key {
			matches = append(matches, r)
		}
	}
	var warning error
	for _, r := range slices.Backward(matches) {
		path := filepath.Join(m.ssdPath, r.name())
		s := m.newSession()
		s.pos = int(r.Tokens)
		s.rows = make(vector, wide)
		s.pleHistory = make(vector, 9*wide)
		if m.MTP {
			s.draft = &session{Model: m, pos: s.pos - 1}
		}
		err = readChecked(path, func(src io.Reader) error {
			hdr, err := readRecord(src)
			if err != nil {
				return err
			}
			if hdr.prefixHeader != r.prefixHeader || !slices.Equal(hdr.chunks, r.chunks) {
				return errors.New("prefix record changed")
			}
			for _, v := range []any{&s.prev, s.pleHistory, s.rows} {
				if err := binary.Read(src, binary.LittleEndian, v); err != nil {
					return err
				}
			}
			return dev.PrefixState(s.pos, s.pos, s.pos, m.MTP, src, nil)
		})
		from := 0
		for _, c := range r.chunks {
			if err != nil {
				break
			}
			err = readChecked(filepath.Join(m.ssdPath, c.name()), func(src io.Reader) error { return dev.PrefixState(from, int(c.End), s.pos, m.MTP, src, nil) })
			from = int(c.End)
		}
		if err != nil {
			// Drop a damaged commit, never delete a shared block here. The
			// catalog reclaims unreferenced files at the next transaction.
			if errors.Is(err, errPrefixCorrupt) || errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, io.EOF) {
				err = errors.Join(err, os.Remove(path))
			}
			warning = err
			continue
		}
		now := time.Now()
		if err = os.Chtimes(path, now, now); err != nil {
			warning = err
		}
		s.chunks = r.chunks
		m.cached, m.prefix = s, slices.Clone(prompt[:s.pos])
		return true, warning
	}
	return false, warning
}

// Frequent early boundaries help short documents. Space later ones farther
// apart because each independent recurrent checkpoint costs about 63 MiB.
func nextBoundary(pos int) int {
	step := 4096
	if pos >= 16384 {
		step = 16384
	}
	return (pos/step + 1) * step
}

func (m *Model) prefillPrompt(prompt []int, result *Result) (*session, vector) {
	ramHit := m.ReusePrefix && m.cached != nil && (m.cached.draft != nil) == m.MTP &&
		len(prompt) > len(m.prefix) && slices.Equal(prompt[:len(m.prefix)], m.prefix)
	limit, minInput := len(prompt), 4096
	if m.ssdTokens > 0 {
		limit, minInput = m.ssdTokens, m.ssdTokens
	}
	useDisk := m.ssdPath != "" && len(prompt) >= minInput
	diskHit := false
	// A short continuation already resident in RAM is cheaper than reading
	// a long chain. For larger suffixes, look for a longer disk checkpoint.
	if useDisk && (!ramHit || len(prompt)-len(m.prefix) >= 4096) {
		after := 0
		if ramHit {
			after = len(m.prefix)
		}
		t := time.Now()
		diskHit, result.SSDError = m.loadPrefix(prompt, after)
		// A failed upload may have replaced the old GPU state.
		ramHit = ramHit && m.cached != nil
		if diskHit {
			result.SSDLoad = time.Since(t)
		}
	}
	s := m.cached
	if ramHit || diskHit {
		result.Cached = len(m.prefix)
		m.ClearPrefix()
	} else {
		s = m.newSession()
		if m.MTP {
			s.draft = &session{Model: m}
		}
	}
	if s.pos == len(prompt) {
		x, _ := s.mix("output_hc", s.rows)
		return s, x
	}
	var x vector
	for s.pos < len(prompt) {
		end := len(prompt)
		save := useDisk && s.pos < limit
		if save {
			end = limit
			if m.ssdTokens == 0 {
				end = min(end, nextBoundary(s.pos))
				// Measure growth since the last *disk* checkpoint, not just
				// this turn. Many short RAM continuations must also persist.
				if end == limit && len(s.chunks) > 0 && result.SSDError == nil {
					last := int(s.chunks[len(s.chunks)-1].End)
					if last <= result.Cached && end-last < 4096 {
						save = false
					}
				}
			}
		}
		x = s.prefill(prompt[s.pos:end])
		if s.err != nil {
			return s, nil
		}
		if save {
			t := time.Now()
			if err := m.savePrefix(prompt[:end], s); err != nil {
				result.SSDError = err
				useDisk = false
			} else {
				result.SSDSave += time.Since(t)
			}
		}
	}
	return s, x
}
