package qwen4

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"sync"
	"unsafe"

	mmap "github.com/edsrzf/mmap-go"
)

// Qwen3VL merger in the pinned BF16 projectors. Each four adjacent 16px
// patches form one language-model embedding, ordered by 2x2 blocks.
const (
	visionWidth = 1152
	visionFFN   = 4304
	visionHead  = 72
	imagePad    = 248056
)

type VisionImage struct {
	Rows, Cols int
	Data       []float32
}

type VisionMul func(x, w, y []float32, k int) error

type projector struct {
	weights map[string][]byte
	mul     VisionMul
	scratch []float32
}

func projectWeights(data []byte, out int) (map[string][]byte, error) {
	header, offset, size := 19776, 1302, 902822144
	digest := "a433fccba9d70df095660b3134ce81d8665d72ff6ac7abdc3dd58e14870beac1"
	if out == flashWidth {
		header, offset, size = 19936, 1472, 907542944
		digest = "5e308a7399703760de0737836094e261608f3d5c2a6614d3e3ca1ed41b7dfa51"
	}
	if (out != width && out != flashWidth) || len(data) != size || fmt.Sprintf("%x", sha256.Sum256(data[:header])) != digest {
		return nil, errors.New("expected the matching BF16 vision projector")
	}
	r := cursor(data[offset:header])
	weights := map[string][]byte{}
	for range 334 {
		name, dims := r.str(), r.u32()
		n := 1
		for range dims {
			n *= r.u64()
		}
		kind, begin := r.u32(), header+r.u64()
		bytes := 4
		if kind == 30 {
			bytes = 2
		}
		weights[name] = data[begin : begin+n*bytes]
	}
	return weights, nil
}

func EncodeImages(path string, out int, imgs []image.Image, mul VisionMul) ([]VisionImage, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open vision projector: %w", err)
	}
	defer f.Close()
	data, err := mmap.Map(f, mmap.RDONLY, 0)
	if err != nil {
		return nil, err
	}
	defer data.Unmap()
	weights, err := projectWeights(data, out)
	if err != nil {
		return nil, err
	}
	p := projector{weights: weights, mul: mul, scratch: make([]float32, 4608*4608)}
	result := make([]VisionImage, len(imgs))
	for i, img := range imgs {
		result[i], err = p.encode(img, out)
		if err != nil {
			return nil, err
		}
	}
	return result, nil
}

func (p *projector) floats(key string) []float32 {
	b := p.weights[key]
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func (p *projector) linear(key string, x, y []float32, k int) error {
	b := p.weights[key+".weight"]
	w := p.scratch[:len(b)/2]
	for i := range w {
		w[i] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b[2*i:])) << 16)
	}
	if err := p.mul(x, w, y, k); err != nil {
		return err
	}
	bias := p.floats(key + ".bias")
	for i := range y {
		y[i] += bias[i%len(bias)]
	}
	return nil
}

func (p *projector) norm(key string, x, y []float32) {
	w, b := p.floats(key+".weight"), p.floats(key+".bias")
	for i := 0; i < len(x); i += visionWidth {
		row := x[i : i+visionWidth]
		var mean, variance float32
		for _, v := range row {
			mean += v
		}
		mean /= visionWidth
		for _, v := range row {
			variance += (v - mean) * (v - mean)
		}
		inv := float32(1 / math.Sqrt(float64(variance/visionWidth)+1e-6))
		for j, v := range row {
			y[i+j] = (v-mean)*inv*w[j] + b[j]
		}
	}
}

func patchXY(i, cols int) (int, int) { return i/4%cols*2 + i%2, i/4/cols*2 + i%4/2 }

// Bound the quadratic attention work while retaining the aspect ratio.
func visionSize(w, h int) (int, int) {
	scale := min(1.0, 320/float64(max(w, h)))
	return max(1, int(math.Round(float64(w)*scale/32))), max(1, int(math.Round(float64(h)*scale/32)))
}

func (p *projector) patches(img image.Image, cols, rows int, x []float32) error {
	n := 4 * cols * rows
	bounds := img.Bounds()
	pixels := make([]float32, n*768)
	for i := range n {
		px, py := patchXY(i, cols)
		for j := range 256 {
			u := (2*(px*16+j%16) + 1) * bounds.Dx() / (64 * cols)
			v := (2*(py*16+j/16) + 1) * bounds.Dy() / (64 * rows)
			c := color.RGBAModel.Convert(img.At(bounds.Min.X+u, bounds.Min.Y+v)).(color.RGBA)
			for ch, value := range [3]byte{c.R, c.G, c.B} {
				pixels[i*768+ch*256+j] = float32(int(value)+255-int(c.A))/127.5 - 1
			}
		}
	}
	// A still image repeats the same frame twice. Fold the temporal weights.
	a, b := p.floats("v.patch_embd.weight"), p.floats("v.patch_embd.weight.1")
	w := p.scratch[:len(a)]
	for i := range a {
		w[i] = a[i] + b[i]
	}
	if err := p.mul(pixels, w, x, 768); err != nil {
		return err
	}
	pos, bias := p.floats("v.position_embd.weight"), p.floats("v.patch_embd.bias")
	for i := range n {
		u, v := patchXY(i, cols)
		fx, fy := float32(47*u)/float32(cols*2-1), float32(47*v)/float32(rows*2-1)
		x0, y0 := int(fx), int(fy)
		dx, dy := fx-float32(x0), fy-float32(y0)
		for j := range visionWidth {
			at := func(y, x int) float32 { return pos[(min(y, 47)*48+min(x, 47))*visionWidth+j] }
			x[i*visionWidth+j] += bias[j] + (1-dy)*((1-dx)*at(y0, x0)+dx*at(y0, x0+1)) + dy*((1-dx)*at(y0+1, x0)+dx*at(y0+1, x0+1))
		}
	}
	return nil
}

func visionAttention(qkv, out []float32, cols int) {
	const d = visionHead
	const h = visionWidth
	n := len(out) / h
	var wg sync.WaitGroup
	for head := range h / d {
		wg.Go(func() {
			row := func(i, k int) []float32 { base := (3*i+k)*h + head*d; return qkv[base : base+d] }
			for i := range n {
				x, y := patchXY(i, cols)
				for j := range d / 2 {
					pos := y
					if j >= d/4 {
						pos = x
					}
					sn, cs := math.Sincos(float64(pos) * math.Pow(1e4, -float64(j%(d/4))/(d/4)))
					for k := range 2 {
						v := row(i, k)
						a, b := v[j], v[j+d/2]
						v[j], v[j+d/2] = a*float32(cs)-b*float32(sn), b*float32(cs)+a*float32(sn)
					}
				}
			}
			scores := make([]float32, n)
			for i := range n {
				q := row(i, 0)
				peak := float32(-math.MaxFloat32)
				for j := range n {
					k := row(j, 1)
					var dot float32
					for l := range d {
						dot += q[l] * k[l]
					}
					scores[j] = dot / float32(math.Sqrt(d))
					peak = max(peak, scores[j])
				}
				var sum float32
				dst := out[i*h+head*d:][:d]
				clear(dst)
				for j, v := range scores {
					prob := float32(math.Exp(float64(v - peak)))
					sum += prob
					for l, val := range row(j, 2) {
						dst[l] += prob * val
					}
				}
				for l := range dst {
					dst[l] /= sum
				}
			}
		})
	}
	wg.Wait()
}

func (p *projector) encode(img image.Image, out int) (VisionImage, error) {
	const h = visionWidth
	cols, rows := visionSize(img.Bounds().Dx(), img.Bounds().Dy())
	n := 4 * cols * rows
	x := make([]float32, n*h)
	y := make([]float32, len(x))
	z := make([]float32, n*visionFFN)
	if err := p.patches(img, cols, rows, x); err != nil {
		return VisionImage{}, err
	}
	for i := range 27 {
		key := fmt.Sprintf("v.blk.%d.", i)
		p.norm(key+"ln1", x, y)
		qkv := z[:3*n*h]
		if err := p.linear(key+"attn_qkv", y, qkv, h); err != nil {
			return VisionImage{}, err
		}
		visionAttention(qkv, y, cols)
		if err := p.linear(key+"attn_out", y, z[:len(x)], h); err != nil {
			return VisionImage{}, err
		}
		for j := range x {
			x[j] += z[j]
		}
		p.norm(key+"ln2", x, y)
		if err := p.linear(key+"ffn_up", y, z, h); err != nil {
			return VisionImage{}, err
		}
		for j, v := range z {
			z[j] = .5 * v * (1 + float32(math.Tanh(.7978845608028654*float64(v+.044715*v*v*v))))
		}
		if err := p.linear(key+"ffn_down", z, y, visionFFN); err != nil {
			return VisionImage{}, err
		}
		for j := range x {
			x[j] += y[j]
		}
	}
	p.norm("v.post_ln", x, y)
	if err := p.linear("mm.0", y, x, 4*h); err != nil {
		return VisionImage{}, err
	}
	for j, v := range x {
		x[j] = .5 * v * (1 + float32(math.Erf(float64(v)/math.Sqrt2)))
	}
	data := make([]float32, cols*rows*out)
	if err := p.linear("mm.2", x, data, 4*h); err != nil {
		return VisionImage{}, err
	}
	return VisionImage{Rows: rows, Cols: cols, Data: data}, nil
}
