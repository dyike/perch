package speech

import (
	"context"
	"errors"
	"math"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const audioPrefix = "thinker.audio_tower."

// Slaney triangular filters, 25 ms Hann window, 10 ms hop. The centered
// spectrogram drops its final frame and pads each 100-frame tile with zeros.
var melTables = sync.OnceValues(func() ([]float32, []float32) {
	basis := make([]float32, 201*400*2)
	filters := make([]float32, 128*201)
	var hz [130]float64
	step := math.Log(6.4) / 27
	for i := range hz {
		m := (15 + math.Log(8)/step) * float64(i) / 129
		hz[i] = 200 * m / 3
		if m >= 15 {
			hz[i] = 1000 * math.Exp((m-15)*step)
		}
	}
	for b := range 201 {
		for j := range 400 {
			angle := 2 * math.Pi * float64(j) / 400
			w := 0.5 - 0.5*math.Cos(angle)
			s, c := math.Sincos(float64(b) * angle)
			basis[800*b+2*j], basis[800*b+2*j+1] = float32(c*w), float32(s*w)
		}
		for i := range 128 {
			l, m, r := hz[i], hz[i+1], hz[i+2]
			f := float64(40 * b)
			filters[i*201+b] = float32(2 * max(0., min((f-l)/(m-l), (r-f)/(r-m))) / (r - l))
		}
	}
	return basis, filters
})

func mel(samples []float32) ([]float32, int) {
	basis, filters := melTables()
	frames := len(samples) / 160
	out := make([]float32, ((frames+99)/100)*12800)
	var wg sync.WaitGroup
	for worker := range min(16, frames) {
		wg.Go(func() {
			var x [400]float32
			var power [201]float32
			for i := worker; i < frames; i += 16 {
				for j := range x {
					t := i*160 + j - 200
					if t < 0 {
						t = -t
					}
					if t >= len(samples) {
						t = 2*len(samples) - 2 - t
					}
					x[j] = samples[t]
				}
				for b := range power {
					var re, im float32
					a := basis[b*800:][:800]
					for j, v := range x {
						re += v * a[j*2]
						im += v * a[j*2+1]
					}
					power[b] = re*re + im*im
				}
				for j := range 128 {
					var v float32
					for b, p := range power {
						v += p * filters[j*201+b]
					}
					out[i/100*12800+j*100+i%100] = float32(math.Log10(float64(max(v, 1e-10))))
				}
			}
		})
	}
	wg.Wait()
	peak := float32(-10)
	for i := range frames {
		for j := range 128 {
			peak = max(peak, out[i/100*12800+j*100+i%100])
		}
	}
	for i := range frames {
		for j := range 128 {
			k := i/100*12800 + j*100 + i%100
			out[k] = (max(out[k], peak-8) + 4) / 4
		}
	}
	return out, frames
}

// Each 100-frame audio tile restarts at position zero.
var audioPositions = sync.OnceValue(func() []float32 {
	positions := make([]float32, 13*1024)
	for j := range 512 {
		freq := math.Pow(10000, -float64(j)/511)
		for i := range 13 {
			s, c := math.Sincos(float64(i) * freq)
			positions[i*1024+j], positions[i*1024+j+512] = float32(s), float32(c)
		}
	}
	return positions
})

func (g *Engine) audio(samples []float32) matrix {
	features, frames := mel(samples)
	n := frames/100*13 + (frames%100+7)/8
	x := g.buf(n, 1024)
	mark := g.top
	for start := 0; start < len(features)/12800; start += 4 {
		batch := min(4, len(features)/12800-start)
		h, w, c := 128, 100, 1
		a := g.put(features[start*12800:(start+batch)*12800], 1)
		for i := 1; i <= 3; i++ {
			col := g.buf(batch*((h+1)/2)*((w+1)/2), 9*c)
			check(g.unfold(a.p, col.p, int32(col.size()), int32(h), int32(w), int32(c)))
			a = g.fc(col, audioPrefix+"conv2d"+strconv.Itoa(i))
			g.apply(a, matrix{}, matrix{}, 1)
			h, w, c = (h+1)/2, (w+1)/2, 480
			if a.k != c {
				panic(errors.New("invalid ASR convolution width"))
			}
		}
		flat := g.buf(batch*13, 7680)
		check(g.unfold(a.p, flat.p, int32(flat.size()), 0, 0, 0))
		proj := g.fc(flat, audioPrefix+"conv_out")
		count := min(n-start*13, batch*13)
		g.copy(x.rows(start*13, count), proj.rows(0, count))
		g.top = mark
	}
	positions := make([]float32, x.size())
	for i := 0; i < len(positions); i += 13 * 1024 {
		copy(positions[i:], audioPositions())
	}
	g.apply(x, g.put(positions, 1024), matrix{}, 3)
	for i := range 24 {
		g.top = mark
		p := audioPrefix + "layers." + strconv.Itoa(i) + "."
		a := p + "self_attn."
		h := g.norm(x, p+"self_attn_layer_norm", 1)
		y := g.attn(g.fc(h, a+"q_proj"), g.fc(h, a+"k_proj"), g.fc(h, a+"v_proj"), 0, 64, 0)
		g.apply(x, g.fc(y, a+"out_proj"), matrix{}, 3)
		h = g.fc(g.norm(x, p+"final_layer_norm", 1), p+"fc1")
		g.apply(h, matrix{}, matrix{}, 1)
		g.apply(x, g.fc(h, p+"fc2"), matrix{}, 3)
	}
	g.top = mark
	h := g.fc(g.norm(x, audioPrefix+"ln_post", 1), audioPrefix+"proj1")
	g.apply(h, matrix{}, matrix{}, 1)
	return g.fc(h, audioPrefix+"proj2")
}

type Transcript struct {
	Text     string `json:"text"`
	Language string `json:"language,omitempty"`
}

func (g *Engine) Transcribe(ctx context.Context, samples []float32, language, prompt string, emit func(string) error) (result Transcript, err error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	defer catch(&err)
	if g.h == 0 || g.tts || len(samples) < 400 || strings.Contains(prompt, "<|") {
		return result, errors.New("expected ASR engine and at least 25 ms of audio")
	}
	language = languageName(language)
	if language == "auto" {
		language = ""
	}
	if language != "" {
		if len(language) > 32 || strings.IndexFunc(language, func(c rune) bool { return c < 'a' || c > 'z' }) >= 0 {
			return result, errors.New("invalid ASR language")
		}
		language = strings.ToUpper(language[:1]) + language[1:]
	}
	for len(samples) >= 400 {
		if err = ctx.Err(); err != nil {
			return result, err
		}
		// Split longer recordings at a low-energy point in the last two seconds.
		length := min(len(samples), 30*16000)
		if length < len(samples) {
			best := math.Inf(1)
			for i := length - 32000; i < 30*16000; i += 320 {
				var energy float64
				for _, v := range samples[i : i+320] {
					energy += float64(v * v)
				}
				if energy <= best {
					length, best = i+160, energy
				}
			}
		}
		g.top = 0
		audio := g.audio(samples[:length])
		samples = samples[length:]
		ids := append([]int{151644, 8948, 198}, g.tok.Encode(prompt)...)
		ids = append(ids, 151645, 198, 151644, 872, 198, 151669)
		offset := len(ids)
		ids = append(ids, 151670, 151645, 198, 151644, 77091, 198)
		if language != "" {
			ids = append(ids, g.tok.Encode("language "+language+"<asr_text>")...)
		}
		if len(ids)+audio.n > 1024 {
			return result, errors.New("ASR prompt too long")
		}
		d := g.decoder("thinker.model", 28, 2048, len(ids)+audio.n+512)
		mark := g.top
		// Leave the audio span empty instead of embedding placeholder tokens.
		w := g.packed["thinker.model.embed_tokens.weight"]
		x := g.buf(len(ids)+audio.n, audio.k)
		g.embedInto(x.rows(0, offset), w, ids[:offset])
		g.copy(x.rows(offset, audio.n), audio)
		g.embedInto(x.rows(offset+audio.n, len(ids)-offset), w, ids[offset:])
		var buf strings.Builder
		ready := language != ""
		firstPiece := true
		if ready {
			result.Language = language
		}
		for token := range 512 {
			if err = ctx.Err(); err != nil {
				return result, err
			}
			h := g.forward(d, x)
			id := g.bestToken(g.asrScores(h.rows(h.n-1, 1)))
			if id == 151643 || id == 151645 {
				break
			}
			if token == 511 {
				return result, errors.New("ASR generation limit reached")
			}
			if id == 151704 {
				result.Language = strings.TrimSpace(strings.TrimPrefix(buf.String(), "language "))
				buf.Reset()
				ready = true
			} else {
				piece, e := g.tok.Piece(id)
				if e != nil {
					return result, e
				}
				buf.WriteString(piece)
				if ready && utf8.ValidString(buf.String()) {
					text := buf.String()
					buf.Reset()
					if firstPiece {
						text = strings.TrimLeft(text, " \n\t")
						if text == "" {
							g.top = mark
							x = g.embed("thinker.model.embed_tokens", []int{id})
							continue
						}
						if result.Text != "" && result.Language != "Chinese" && result.Language != "Japanese" {
							text = " " + text
						}
						firstPiece = false
					}
					result.Text += text
					if emit != nil {
						if err = emit(text); err != nil {
							return result, err
						}
					}
				}
			}
			g.top = mark
			x = g.embed("thinker.model.embed_tokens", []int{id})
		}
	}
	result.Text = strings.TrimSpace(result.Text)
	return result, nil
}

func languageName(s string) string {
	s = strings.ToLower(strings.TrimSpace(s))
	if name, ok := map[string]string{"zh": "chinese", "en": "english", "de": "german", "it": "italian", "ja": "japanese", "ko": "korean", "ru": "russian", "pt": "portuguese", "fr": "french", "es": "spanish"}[s]; ok {
		return name
	}
	return s
}

func (g *Engine) asrScores(h matrix) matrix {
	if h.n != 1 || h.k != 2048 {
		panic(errors.New("invalid ASR projection input"))
	}
	n := 0
	for _, w := range g.asrHead {
		n += w.n
	}
	scores := g.buf(n, 1)
	offset := 0
	for _, w := range g.asrHead {
		check(g.bfLinear(h.p, w.p, scores.rows(offset, w.n).p, int32(w.k), int32(w.n), int32(w.stride), 1))
		offset += w.n
	}
	scores = scores.reshape(n)
	if bias, ok := g.weights["thinker.lm_head.bias"]; ok {
		g.apply(scores, bias, matrix{}, 0)
	}
	return scores
}
