//go:build hip && linux && amd64

package hip

import (
	"errors"
	"fmt"
	"io"
	"unsafe"

	"github.com/dyike/perch/internal/compute"
)

func (p *Packed) PrefixFormat() string {
	// Increment this version when layout or inference semantics change.
	format := fmt.Sprintf("hip-v2/half=%t/narrow=%t/fma=%t/gufo=%t/int8=%t/mixed=%t/halfdown=%t", p.halfKV, p.narrowProjections, p.gdnFMA, p.GufoPrefill, p.WideInt8, p.mixed, p.HalfDown)
	if !p.GufoPrefill && p.HalfOutput {
		format += "/half-output"
	}
	if p.DisablePackedEmbedding {
		format += "/host-embedding"
	}
	return format
}

// PrefixState streams only committed rows. The draft trails the trunk by one
// token. Only the unfinished four-token block needs unpooled index keys.
func (p *Packed) PrefixState(from, n, total int, mtp bool, src io.Reader, dst io.Writer) error {
	if (src == nil) == (dst == nil) || from < 0 || from > n || n < 2 || total < n || total > compute.QwenContext || len(p.active) != 0 || p.step.host != nil {
		return errors.New("invalid HIP prefix state")
	}
	if err := p.check("sync prefix", p.mapped.sync(0)); err != nil {
		return err
	}
	// Keep HIP calls on the inference goroutine. While it uploads block i,
	// the next read (including CRC) fills the other buffer. Join on errors
	// too, before the caller closes the file or examines the checksum.
	buf := make([]byte, 16<<20)
	var next []byte
	if src != nil {
		next = make([]byte, len(buf))
	}
	ready := make(chan error, 1)
	read := func(b []byte) { _, err := io.ReadFull(src, b); ready <- err }
	transfer := func(ptr uintptr, size int) error {
		if src != nil && size > 0 {
			if _, err := io.ReadFull(src, buf[:min(size, len(buf))]); err != nil {
				return err
			}
		}
		for size > 0 {
			chunk := buf[:min(size, len(buf))]
			size -= len(chunk)
			addr := (*float32)(unsafe.Pointer(&chunk[0]))
			bytes := uintptr(len(chunk))
			if src != nil {
				if size > 0 {
					go read(next[:min(size, len(next))])
				}
				err := p.check("restore prefix", p.upload(ptr, addr, bytes, hostToDevice))
				if size > 0 {
					err = errors.Join(err, <-ready)
					buf, next = next, buf
				}
				if err != nil {
					return err
				}
			} else {
				if err := p.check("save prefix", p.download(addr, ptr, bytes, deviceToHost)); err != nil {
					return err
				}
				if n, err := dst.Write(chunk); err != nil {
					return err
				} else if n != len(chunk) {
					return io.ErrShortWrite
				}
			}
			ptr += bytes
		}
		return nil
	}
	// Equal endpoints select private state. Append-only KV and completed
	// index blocks live in separate files and can be shared across branches.
	private := from == n
	if private {
		if err := transfer(p.state, checkpointBytes); err != nil {
			return err
		}
	}
	for i := range p.banks {
		start, rows, capacity := from, n, total
		if i == 0 {
			if !mtp {
				continue
			}
			start = max(0, start-1)
			rows--
			capacity--
		}
		b := &p.banks[i]
		if err := p.restoreKV(b); err != nil {
			return err
		}
		base := rows &^ 3
		if src != nil {
			// Allocate once for the complete chain, before uploading any rows.
			if err := p.growBank(b, 0, capacity); err != nil {
				return err
			}
			if private {
				b.rawBase = base
			}
		}
		if b.ptr == 0 || b.rows < rows {
			return fmt.Errorf("missing prefix bank %d", i)
		}
		if private {
			if b.rawBase > base || rows-b.rawBase > rawWindow {
				return fmt.Errorf("invalid raw index window in bank %d", i)
			}
			if err := transfer(b.raw()+uintptr(base-b.rawBase)*512, (rows-base)*512); err != nil {
				return err
			}
			continue
		}
		stride := b.planeBytes() / uintptr(b.rows)
		for _, plane := range []uintptr{b.ptr, b.ptr + b.planeBytes()} {
			if err := transfer(plane+uintptr(start)*stride, (rows-start)*int(stride)); err != nil {
				return err
			}
		}
		if err := transfer(b.pooled()+uintptr(start/4)*512, (rows/4-start/4)*512); err != nil {
			return err
		}
		if src != nil {
			if err := p.packDecodeKeys(b, start/4, rows/4); err != nil {
				return err
			}
		}
	}
	return nil
}
