package main

import (
	"encoding/binary"
	"io"
)

// Directly decode the 16 kHz mono PCM16 input expected by the ASR frontend.
// Other sample rates, variants and compressed formats go through FFmpeg.
func pcm16WAV(r io.ReaderAt, size int64) []float32 {
	var h [24]byte
	if size < 44 {
		return nil
	}
	if _, err := r.ReadAt(h[:12], 0); err != nil || string(h[:4]) != "RIFF" || string(h[8:12]) != "WAVE" || int64(binary.LittleEndian.Uint32(h[4:]))+8 != size {
		return nil
	}
	ready := false
	for off := int64(12); off+8 <= size && off < 1<<20; {
		if _, err := r.ReadAt(h[:8], off); err != nil {
			return nil
		}
		off += 8
		n := int64(binary.LittleEndian.Uint32(h[4:]))
		if n > size-off {
			return nil
		}
		switch string(h[:4]) {
		case "fmt ":
			if n != 16 || ready {
				return nil
			}
			if _, err := r.ReadAt(h[:16], off); err != nil {
				return nil
			}
			if binary.LittleEndian.Uint32(h[:]) != 0x10001 || binary.LittleEndian.Uint32(h[4:]) != 16000 || binary.LittleEndian.Uint32(h[8:]) != 32000 || binary.LittleEndian.Uint32(h[12:]) != 16<<16|2 {
				return nil
			}
			ready = true
		case "data":
			if !ready || n < 800 || n > 32<<20 || n%2 != 0 || off+n != size {
				return nil
			}
			buf := make([]byte, n)
			if _, err := r.ReadAt(buf, off); err != nil {
				return nil
			}
			samples := make([]float32, n/2)
			for i := range samples {
				samples[i] = float32(int16(binary.LittleEndian.Uint16(buf[i*2:]))) / 32768
			}
			return samples
		}
		off += n + (n & 1)
	}
	return nil
}
