// Package speech runs the fixed Qwen3-ASR 1.7B and Qwen3-TTS CustomVoice checkpoints.
package speech

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/dyike/perch/internal/tokenizer/qwen"
	"github.com/ebitengine/purego"
	mmap "github.com/edsrzf/mmap-go"
)

type matrix struct {
	p    uintptr
	n, k int
}

func (a matrix) size() int { return a.n * a.k }
func (a matrix) rows(i, n int) matrix {
	if i < 0 || n <= 0 || i+n > a.n {
		panic(fmt.Errorf("invalid speech row %d+%d of %d", i, n, a.n))
	}
	return matrix{a.p + uintptr(4*i*a.k), n, a.k}
}

func (a matrix) reshape(k int) matrix {
	if a.size()%k != 0 {
		panic(errors.New("invalid speech reshape"))
	}
	return matrix{a.p, a.size() / k, k}
}

// Packed BF16 weights have a physical row stride independent of their
// logical width. A zero stride denotes losslessly packed 13-bit tiles.
// Never use the FP32 activation row offset for these.
type packedWeight struct {
	p            uintptr
	n, k, stride int
}

func (w packedWeight) size() int { return w.n * w.k }

type ops struct {
	compactBF    func(uintptr, uintptr, int32, *int32) int32
	bfAdd        func(uintptr, uintptr, uintptr, int32, int32, int32) int32
	lookupCodes  func(*[16][2]uintptr, uintptr, uintptr, int32) int32
	padRows      func(uintptr, uintptr, int32, int32, int32) int32
	projectGroup func(uintptr, uintptr, uintptr, uintptr, uintptr, uintptr, int32, int32) int32
	rotateGroup  func(uintptr, uintptr, uintptr, uintptr, int32) int32
	greedy       func(uintptr, int32, uintptr) int32
	bfBatch      func(uintptr, uintptr, uintptr, uintptr, uintptr, int32, int32, int32, int32) int32
	choose       func(uintptr, uintptr, uintptr, uintptr, uintptr) int32
	bfLinear     func(uintptr, uintptr, uintptr, int32, int32, int32, int32) int32
	conv         func(uintptr, uintptr, uintptr, uintptr, uintptr, int32, int32, int32, int32, int32, int32) int32
	initBlas     func(*uintptr) int32
	closeBlas    func(uintptr) int32
	allocBuf     func(*uintptr, uintptr) int32
	freeBuf      func(uintptr) int32
	copyBuf      func(uintptr, uintptr, uintptr, int32) int32
	linear       func(uintptr, uintptr, uintptr, uintptr, int32, int32, int32) int32
	normalize    func(uintptr, uintptr, uintptr, uintptr, int32, int32, int32) int32
	point        func(uintptr, uintptr, uintptr, int32, int32, int32) int32
	rope         func(uintptr, int32, int32, int32, int32, int32) int32
	attention    func(uintptr, uintptr, uintptr, uintptr, int32, int32, int32, int32, int32) int32
	unfold       func(uintptr, uintptr, int32, int32, int32, int32) int32
}

type Engine struct {
	asrHead []packedWeight
	packed  map[string]packedWeight
	books   [16][2]uintptr
	mu      sync.Mutex
	ops
	lib, h, arena uintptr
	top           int
	allocations   []uintptr
	weights       map[string]matrix
	tok           *qwen.Tokenizer
	tts           bool
}

func check(rc int32) {
	if rc != 0 {
		_, file, line, _ := runtime.Caller(1)
		panic(fmt.Errorf("speech HIP error %d at %s:%d", rc, filepath.Base(file), line))
	}
}

// Stop a failed GPU operation before any dependent kernels can run.
func catch(err *error) {
	if e := recover(); e != nil {
		*err = fmt.Errorf("speech: %v", e)
	}
}

func Open(dir string, tts bool) (model *Engine, err error) {
	g := &Engine{packed: make(map[string]packedWeight), tts: tts, weights: make(map[string]matrix)}
	defer func() {
		if err != nil {
			g.Close()
		}
	}()
	defer catch(&err)
	config, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var meta struct {
		Model   string `json:"model_type"`
		Variant string `json:"tts_model_type"`
		Size    string `json:"tts_model_size"`
	}
	if json.Unmarshal(config, &meta) != nil || !tts && meta.Model != "qwen3_asr" || tts && (meta.Model != "qwen3_tts" || meta.Variant != "custom_voice" || meta.Size != "1b7") {
		return nil, errors.New("expected Qwen3-ASR 1.7B or Qwen3-TTS 1.7B CustomVoice checkpoint")
	}
	g.tok, err = qwen.LoadSpeech(dir)
	if err != nil {
		return nil, err
	}
	g.lib, err = purego.Dlopen("build/speech.so", purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		return nil, err
	}
	for key, fn := range map[string]any{
		"compactBF":    &g.compactBF,
		"bfAdd":        &g.bfAdd,
		"lookupCodes":  &g.lookupCodes,
		"padRows":      &g.padRows,
		"projectGroup": &g.projectGroup,
		"rotateGroup":  &g.rotateGroup,
		"choose":       &g.choose,
		"bfBatch":      &g.bfBatch,
		"greedy":       &g.greedy,
		"bfLinear":     &g.bfLinear,
		"conv":         &g.conv,
		"initBlas":     &g.initBlas,
		"closeBlas":    &g.closeBlas,
		"allocBuf":     &g.allocBuf,
		"freeBuf":      &g.freeBuf,
		"copyBuf":      &g.copyBuf,
		"linear":       &g.linear,
		"normalize":    &g.normalize,
		"point":        &g.point,
		"rope":         &g.rope,
		"attention":    &g.attention,
		"unfold":       &g.unfold,
	} {
		purego.RegisterLibFunc(fn, g.lib, key)
	}
	check(g.initBlas(&g.h))
	g.arena = g.alloc(arenaSize)
	paths := []string{"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
	if tts {
		paths = []string{"model.safetensors", "speech_tokenizer/model.safetensors"}
	}
	for _, path := range paths {
		if err = g.load(filepath.Join(dir, path)); err != nil {
			return nil, err
		}
	}
	if tts {
		g.loadBooks()
		if g.packed["talker.codec_head.weight"].k != 2048 || g.weights["decoder.decoder.6.conv.weight"].n != 1 {
			return nil, errors.New("invalid CustomVoice checkpoint")
		}
	} else if len(g.asrHead) == 0 {
		return nil, errors.New("expected Qwen3-ASR 1.7B checkpoint")
	}
	return g, nil
}

func (g *Engine) Close() {
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.h != 0 {
		g.closeBlas(g.h)
		g.h = 0
	}
	for _, p := range g.allocations {
		g.freeBuf(p)
	}
	g.allocations = nil
	if g.lib != 0 {
		purego.Dlclose(g.lib)
		g.lib = 0
	}
}

func (g *Engine) alloc(n int) uintptr {
	var p uintptr
	check(g.allocBuf(&p, uintptr(n)*4))
	g.allocations = append(g.allocations, p)
	return p
}

const arenaSize = 160 << 20 // float32 elements
func (g *Engine) buf(n, k int) matrix {
	if n <= 0 || k <= 0 || n > (arenaSize-g.top)/k {
		panic(fmt.Errorf("speech workspace exhausted at %d x %d", n, k))
	}
	a := matrix{g.arena + uintptr(4*g.top), n, k}
	g.top += (n*k + 63) &^ 63
	return a
}

// Decode directly from compact tiles. For talker prefill, retain row padding
// on dense fallback and recreate it in scratch for compressed matrices.
// The original BF16 upload stays intact until the entire tile check passes.
func (g *Engine) loadVectors(data []byte, rows, k int, padded bool) packedWeight {
	n := rows * k
	if n <= 0 || n >= arenaSize || k%512 != 0 || len(data) != n*2 {
		panic(errors.New("invalid speech projection dimensions"))
	}
	check(g.copyBuf(g.arena, uintptr(unsafe.Pointer(&data[0])), uintptr(len(data)), 1))
	runtime.KeepAlive(data)
	compact := g.arena + uintptr(n*2)
	var invalid int32
	check(g.compactBF(g.arena, compact, int32(n), &invalid))
	src, words, stride := compact, n/32*13, 0
	if invalid != 0 {
		src, words, stride = g.arena, n/2, k
		if padded {
			w := packedWeight{p: g.alloc(rows * (k + 64) / 2), n: rows, k: k, stride: k + 64}
			check(g.padRows(w.p, src, int32(rows), int32(k), int32(w.stride)))
			return w
		}
	}
	w := packedWeight{p: g.alloc(words), n: rows, k: k, stride: stride}
	check(g.copyBuf(w.p, src, uintptr(words*4), 3))
	return w
}

func (g *Engine) load(path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	data, err := mmap.Map(f, mmap.RDONLY, 0)
	if err != nil {
		return err
	}
	defer data.Unmap()
	if len(data) < 8 || binary.LittleEndian.Uint64(data) > uint64(len(data)-8) {
		return errors.New("invalid safetensors header")
	}
	end := 8 + int(binary.LittleEndian.Uint64(data))
	var index map[string]json.RawMessage
	if err = json.Unmarshal(data[8:end], &index); err != nil {
		return err
	}
	for name, raw := range index {
		if name == "__metadata__" || strings.HasPrefix(name, "encoder.") {
			continue
		}
		var t struct {
			Dtype   string
			Shape   []int
			Offsets [2]int `json:"data_offsets"`
		}
		if json.Unmarshal(raw, &t) != nil || len(t.Shape) == 0 {
			return fmt.Errorf("invalid %s", name)
		}
		bytes := 4
		if t.Dtype == "BF16" {
			bytes = 2
		} else if t.Dtype != "F32" {
			return fmt.Errorf("unsupported dtype %s", t.Dtype)
		}
		n := 1
		for _, d := range t.Shape {
			if d <= 0 || d > (1<<30)/n {
				return fmt.Errorf("invalid %s dimensions", name)
			}
			n *= d
		}
		lo, hi := t.Offsets[0], t.Offsets[1]
		if lo < 0 || hi > len(data)-end || hi-lo != n*bytes {
			return fmt.Errorf("invalid %s offsets", name)
		}
		if bytes == 2 && len(t.Shape) >= 2 && (n/t.Shape[0])%4 == 0 && !strings.Contains(name, "codec_embedding") {
			w := packedWeight{n: t.Shape[0], k: n / t.Shape[0]}
			w.stride = w.k
			if name == "thinker.lm_head.weight" && w.k == 2048 {
				// Isolate outliers to a single shard instead of falling back for
				// the entire vocabulary. This also bounds upload scratch space.
				for i := 0; i < w.n; i += 8192 {
					rows := min(w.n-i, 8192)
					off := end + lo + i*w.k*2
					g.asrHead = append(g.asrHead, g.loadVectors(data[off:off+rows*w.k*2], rows, w.k, false))
				}
				continue
			}
			// Compress the bandwidth-bound talker projections. Leave 6144-wide
			// down projections padded for prefill and single-token decoding.
			if strings.HasPrefix(name, "talker.model.layers.") && w.k == 2048 && w.n%32 == 0 && w.n <= 8192 {
				g.packed[name] = g.loadVectors(data[end+lo:end+hi], w.n, w.k, true)
				continue
			}
			if strings.HasPrefix(name, predictor) && (w.k == 1024 || w.k == 2048 || w.k == 3072) && n < arenaSize {
				g.packed[name] = g.loadVectors(data[end+lo:end+hi], w.n, w.k, false)
				continue
			}
			// Offset adjacent projection rows by one extra 128-byte line.
			// Keep embedding tables and the dense expansion fallback contiguous.
			wide := w.k == 2048 || w.k == 6144
			encoder := strings.HasPrefix(name, audioPrefix) && (w.k == 1024 || w.k == 4096)
			if (wide || encoder) && w.n%32 == 0 && w.n <= 8192 {
				w.stride += 64
			}
			w.p = g.alloc(w.n * w.stride / 2)
			dst := w.p
			if w.stride != w.k {
				if n/2 > arenaSize {
					return errors.New("BF16 matrix exceeds upload workspace")
				}
				dst = g.arena
			}
			check(g.copyBuf(dst, uintptr(unsafe.Pointer(&data[end+lo])), uintptr(n*2), 1))
			if w.stride != w.k {
				check(g.padRows(w.p, dst, int32(w.n), int32(w.k), int32(w.stride)))
			}
			g.packed[name] = w
			continue
		}
		a := matrix{g.alloc(n), t.Shape[0], n / t.Shape[0]}
		dst := a.p
		if bytes == 2 {
			dst = g.arena
			if n/2 > arenaSize || n%2 != 0 {
				return errors.New("invalid BF16 length")
			}
		}
		check(g.copyBuf(dst, uintptr(unsafe.Pointer(&data[end+lo])), uintptr(n*bytes), 1))
		if bytes == 2 {
			check(g.point(a.p, dst, 0, int32(n), 1, 6))
		}
		g.weights[name] = a
	}
	return nil
}

func (g *Engine) weight(name string) matrix {
	w, ok := g.weights[name]
	if !ok {
		panic(fmt.Errorf("missing speech weight %s", name))
	}
	return w
}

func (g *Engine) put(x []float32, k int) matrix {
	a := g.buf(len(x)/k, k)
	if a.size() != len(x) {
		panic(errors.New("invalid upload shape"))
	}
	check(g.copyBuf(a.p, uintptr(unsafe.Pointer(&x[0])), uintptr(len(x)*4), 1))
	runtime.KeepAlive(x)
	return a
}

func (g *Engine) get(a matrix) []float32 {
	x := make([]float32, a.size())
	check(g.copyBuf(uintptr(unsafe.Pointer(&x[0])), a.p, uintptr(4*len(x)), 2))
	runtime.KeepAlive(x)
	return x
}

func (g *Engine) copy(a, b matrix) {
	if a.size() != b.size() {
		panic(errors.New("speech copy dimensions"))
	}
	check(g.copyBuf(a.p, b.p, uintptr(4*a.size()), 3))
}

func (g *Engine) mul(x, w matrix) matrix {
	if x.k != w.k {
		panic(fmt.Errorf("speech linear: %d != %d", x.k, w.k))
	}
	y := g.buf(x.n, w.n)
	check(g.linear(g.h, x.p, w.p, y.p, int32(x.n), int32(x.k), int32(w.n)))
	return y
}

func (g *Engine) fc(x matrix, name string) matrix {
	var y matrix
	key := name + ".weight"
	if w, ok := g.packed[key]; ok {
		if x.k != w.k {
			panic(fmt.Errorf("invalid projection %s", name))
		}
		y = g.buf(x.n, w.n)
		small := x.n <= 2 && (x.k == 1024 || x.k == 2048 || x.k == 3072 || x.k == 6144)
		if small || (w.stride == 0 && w.n%32 != 0) {
			for i := 0; i < x.n; i += 2 {
				check(g.bfLinear(x.rows(i, 1).p, w.p, y.rows(i, 1).p, int32(w.k), int32(w.n), int32(w.stride), int32(min(2, x.n-i))))
			}
		} else if x.k%8 == 0 && w.n%8 == 0 {
			mark := g.top
			size := x.n * x.k / 2
			if w.stride == 0 {
				size += w.n * (w.k + 64) / 2
			}
			scratch := g.buf(1, size)
			check(g.bfBatch(g.h, x.p, w.p, y.p, scratch.p, int32(x.n), int32(x.k), int32(w.n), int32(w.stride)))
			g.top = mark
		} else {
			mark := g.top
			expanded := g.buf(w.n, w.k)
			check(g.point(expanded.p, w.p, 0, int32(w.size()), 1, 6))
			check(g.linear(g.h, x.p, expanded.p, y.p, int32(x.n), int32(x.k), int32(w.n)))
			g.top = mark
		}
	} else {
		y = g.mul(x, g.weight(key))
	}
	if b, ok := g.weights[name+".bias"]; ok {
		g.apply(y, b, matrix{}, 0)
	}
	return y
}

func (g *Engine) apply(x, b, c matrix, op int) {
	if b.p != 0 && ((op == 2 || op == 3) && b.size() != x.size() || op != 2 && op != 3 && b.size() != x.k) || c.p != 0 && c.size() != x.k {
		panic(errors.New("speech pointwise dimensions"))
	}
	check(g.point(x.p, b.p, c.p, int32(x.size()), int32(x.k), int32(op)))
}

func (g *Engine) norm(x matrix, name string, mode int) matrix {
	w, b := g.weight(name+".weight"), g.weights[name+".bias"]
	if w.size() != x.k || b.p != 0 && b.size() != x.k {
		panic(errors.New("speech norm dimensions"))
	}
	y := g.buf(x.n, x.k)
	check(g.normalize(x.p, w.p, b.p, y.p, int32(x.n), int32(x.k), int32(mode)))
	return y
}

// Copy one index back instead of downloading the entire ASR vocabulary.
func (g *Engine) bestToken(scores matrix) int {
	winners := g.buf(1, (scores.k+255)/256)
	check(g.greedy(scores.p, int32(scores.k), winners.p))
	var id int32
	check(g.copyBuf(uintptr(unsafe.Pointer(&id)), winners.p, 4, 2))
	return int(id)
}
