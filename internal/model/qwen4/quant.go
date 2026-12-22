package qwen4

import (
	"encoding/binary"
	"math"
)

const (
	f32   = 0
	f16   = 1
	q5_1  = 7
	q8    = 8
	q3k   = 11
	q4k   = 12
	q5k   = 13
	q6k   = 14
	iq4   = 20
	iq4xs = 23
	bf16  = 30
)

func rowBytes(kind, n int) int {
	switch kind {
	case f32:
		return 4 * n
	case f16, bf16:
		return 2 * n
	case q5_1:
		return n / 32 * 24
	case q8:
		return n / 32 * 34
	case iq4:
		return n / 32 * 18
	case q3k:
		return n / 256 * 110
	case iq4xs:
		return n / 256 * 136
	case q4k:
		return n / 256 * 144
	case q5k:
		return n / 256 * 176
	case q6k:
		return n / 256 * 210
	}
	return 0
}

// 量化块的缩放系数采用 IEEE FP16。预先建表，避免在内层循环重复转换。
var halves [65536]float32

func init() {
	for i := range halves {
		exp, frac := i>>10&31, i&1023
		v := float32(math.Ldexp(float64(1024+frac), exp-25))
		if exp == 0 {
			v = float32(math.Ldexp(float64(frac), -24))
		}
		if exp == 31 {
			v = math.Float32frombits(0x7f800000 | uint32(frac)<<13)
		}
		if i >= 32768 {
			v = -v
		}
		halves[i] = v
	}
}
func half(b []byte) float32 { return halves[binary.LittleEndian.Uint16(b)] }

var codebook = [16]float32{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

// 只展开正在计算的行，避免将 35B 模型整体扩展到 FP32。
func unpack(kind int, b []byte, y []float32) {
	switch kind {
	case f32:
		for i := range y {
			y[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
	case f16:
		for i := range y {
			y[i] = half(b[i*2:])
		}
	case bf16:
		for i := range y {
			y[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[i*2:])) << 16)
		}
	case q3k:
		for len(y) > 0 {
			d := half(b[108:])
			for g := range 16 {
				lo := b[96+g%8] >> uint(4*(g/8)) & 15
				hi := b[104+g%4] >> uint(2*(g/4)) & 3
				scale := d * float32(int(lo|hi<<4)-32)
				for j := range 16 {
					i := 16*g + j
					q := int(b[32+i/128*32+i%32] >> uint(i/32%4*2) & 3)
					if b[i%32]&(1<<uint(i/32)) == 0 {
						q -= 4
					}
					y[i] = scale * float32(q)
				}
			}
			y, b = y[256:], b[110:]
		}
	case iq4xs:
		for len(y) > 0 {
			d := half(b)
			h := binary.LittleEndian.Uint16(b[2:])
			for g := range 8 {
				lo := b[4+g/2] >> uint(4*(g%2)) & 15
				hi := byte(h>>uint(g*2)) & 3
				scale := d * float32(int(lo|hi<<4)-32)
				for j, v := range b[8+16*g : 24+16*g] {
					y[32*g+j] = scale * codebook[v&15]
					y[32*g+j+16] = scale * codebook[v>>4]
				}
			}
			y, b = y[256:], b[136:]
		}
	case iq4:
		for len(y) > 0 {
			d := half(b)
			for i, x := range b[2:18] {
				y[i] = d * codebook[x&15]
				y[i+16] = d * codebook[x>>4]
			}
			b, y = b[18:], y[32:]
		}
	case q5_1:
		for len(y) > 0 {
			scale, offset := half(b), half(b[2:])
			high := binary.LittleEndian.Uint32(b[4:])
			for i, pair := range b[8:24] {
				lo := uint32(pair&15) | (high>>i&1)<<4
				hi := uint32(pair>>4) | (high>>(i+16)&1)<<4
				y[i] = float32(lo)*scale + offset
				y[i+16] = float32(hi)*scale + offset
			}
			b, y = b[24:], y[32:]
		}
	case q8:
		for len(y) > 0 {
			d := half(b)
			for j, x := range b[2:34] {
				y[j] = d * float32(int8(x))
			}
			b, y = b[34:], y[32:]
		}
	case q4k, q5k:
		stride := rowBytes(kind, 256)
		for len(y) > 0 {
			d, m := half(b), half(b[2:])
			s := b[4:16]
			for g := range 8 {
				var scale, minval byte
				if g < 4 {
					scale, minval = s[g]&63, s[g+4]&63
				} else {
					scale = s[g+4]&15 | (s[g-4]>>6)<<4
					minval = s[g+4]>>4 | (s[g]>>6)<<4
				}
				mul, sub := d*float32(scale), m*float32(minval)
				start := stride - 128 + g/2*32
				out := y[g*32 : g*32+32]
				for j, v := range b[start : start+32] {
					q := v >> uint(g%2*4) & 15
					if kind == q5k {
						q |= (b[16+j] >> g & 1) << 4
					}
					out[j] = float32(q)*mul - sub
				}
			}
			b, y = b[stride:], y[256:]
		}
	case q6k:
		for len(y) > 0 {
			d := half(b[208:])
			for g := range 8 {
				start := g/4*64 + g%2*32
				for j, v := range b[start : start+32] {
					lo := v >> uint(g/2%2*4) & 15
					hi := b[128+g/4*32+j] >> uint(g%4*2) & 3
					y[g*32+j] = d * float32(int8(b[192+g*2+j/16])) * float32(int(lo|hi<<4)-32)
				}
			}
			b, y = b[210:], y[256:]
		}
	}
}

func (t *tensor) row(i int) []float32 {
	y := make([]float32, t.cols)
	unpack(t.kind, t.data[i*t.stride:(i+1)*t.stride], y)
	return y
}
func (t *tensor) values() []float32 {
	y := make([]float32, t.cols*t.rows)
	unpack(t.kind, t.data, y)
	return y
}
func dot(a, b []float32) float32 {
	var sum float64
	for i, v := range a {
		sum += float64(v) * float64(b[i])
	}
	return float32(sum)
}
