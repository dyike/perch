package speech

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

var voices = map[string]int{"serena": 3066, "vivian": 3065, "uncle_fu": 3010, "ryan": 3061, "aiden": 2861, "ono_anna": 2873, "sohee": 2864, "eric": 2875, "dylan": 2878}
var languages = map[string]int{"chinese": 2055, "english": 2050, "german": 2053, "italian": 2070, "portuguese": 2071, "spanish": 2054, "japanese": 2058, "korean": 2064, "french": 2061, "russian": 2069, "beijing_dialect": 2074, "sichuan_dialect": 2062}

type Speech struct {
	Input        string `json:"input"`
	Voice        string `json:"voice"`
	Language     string `json:"language"`
	Instructions string `json:"instructions"`
}

const predictor = "talker.code_predictor."
const codec = "talker.model.codec_embedding"

func (g *Engine) prompt(s Speech) (matrix, matrix, error) {
	voice := strings.ToLower(s.Voice)
	if voice == "" {
		voice = "vivian"
	}
	speaker, ok := voices[voice]
	if !ok {
		return matrix{}, matrix{}, fmt.Errorf("unknown CustomVoice speaker %q", voice)
	}
	lang := languageName(s.Language)
	if lang == "" || lang == "auto" || lang == "chinese" {
		if voice == "eric" {
			lang = "sichuan_dialect"
		} else if voice == "dylan" {
			lang = "beijing_dialect"
		}
	}
	prefix := []int{2155, 2156, 2157}
	if lang != "" && lang != "auto" {
		id, ok := languages[lang]
		if !ok {
			return matrix{}, matrix{}, errors.New("unsupported speech language")
		}
		prefix = []int{2154, 2156, id, 2157}
	}
	prefix = append(prefix, speaker)
	if strings.TrimSpace(s.Input) == "" || strings.Contains(s.Input+s.Instructions, "<|") {
		return matrix{}, matrix{}, errors.New("expected plain speech input")
	}
	var ids []int
	if s.Instructions != "" {
		ids = g.tok.Encode("<|im_start|>user\n" + s.Instructions + "<|im_end|>\n")
	}
	ids = append(ids, 151644, 77091, 198)
	role := len(ids)
	ids = append(ids, g.tok.Encode(s.Input)...)
	ids = append(ids, 151673, 151672, 151671)
	if len(ids) > 768 {
		return matrix{}, matrix{}, errors.New("TTS input too long")
	}
	t := g.fc(g.embed("talker.model.text_embedding", ids), "talker.text_projection.linear_fc1")
	g.apply(t, matrix{}, matrix{}, 2)
	t = g.fc(t, "talker.text_projection.linear_fc2")
	bos, pad := t.rows(t.n-2, 1), t.rows(t.n-1, 1)
	x := g.buf(t.n+len(prefix), 2048)
	g.copy(x.rows(0, role), t.rows(0, role))
	w := g.weight(codec + ".weight")
	pos := role
	add := func(text matrix, id int) {
		row := x.rows(pos, 1)
		g.copy(row, text)
		g.apply(row, w.rows(id, 1), matrix{}, 0)
		pos++
	}
	for _, id := range prefix {
		add(pad, id)
	}
	add(bos, 2148)
	for i := role; i < t.n-2; i++ {
		add(t.rows(i, 1), 2148)
	}
	add(pad, 2149)
	return x, pad, nil
}

func (g *Engine) frame(h matrix, first int, d *decoder, next, pad matrix) codes {
	frame := codes{first}
	d.pos = 0
	x := g.buf(2, 2048)
	g.copy(x.rows(0, 1), h)
	g.copy(x.rows(1, 1), g.weight(codec+".weight").rows(first, 1))
	g.copy(next, x.rows(1, 1))
	for j := range 15 {
		p := strconv.Itoa(j)
		y := g.forward(d, g.fc(x, predictor+"small_to_mtp_projection"))
		logits := g.get(g.fc(y.rows(y.n-1, 1), predictor+"lm_head."+p))
		frame[j+1] = slices.Index(logits, slices.Max(logits))
		x = g.weight(predictor+"model.codec_embedding."+p+".weight").rows(frame[j+1], 1)
		g.apply(next, x, matrix{}, 0)
	}
	g.apply(next, pad, matrix{}, 0)
	return frame
}

// Synthesize streams mono 24 kHz signed little-endian PCM. A frame represents 80 ms.
func (g *Engine) Synthesize(ctx context.Context, s Speech, emit func([]byte) error) (err error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	defer catch(&err)
	if g.h == 0 || !g.tts {
		return errors.New("expected TTS engine")
	}
	g.top = 0
	x, pad, err := g.prompt(s)
	if err != nil {
		return err
	}
	const limit = 1024
	talk := g.decoder("talker.model", 28, 2048, x.n+limit)
	pred := g.decoder(predictor+"model", 5, 1024, 16)
	v := vocoder{g, g.decoder("decoder.pre_transformer", 8, 512, limit), map[string][]float32{}}
	next := g.buf(1, 2048)
	mark := g.top
	var seen [2048]bool
	var frames []codes
	for step := range limit {
		if err = ctx.Err(); err != nil {
			return err
		}
		g.top = mark
		h := g.forward(talk, x)
		h = h.rows(h.n-1, 1)
		scores := g.get(g.fc(h, "talker.codec_head"))
		for i, used := range seen {
			if used {
				if scores[i] < 0 {
					scores[i] *= 1.05
				} else {
					scores[i] /= 1.05
				}
			}
		}
		maxScore := slices.Max(scores[:2048])
		if step >= 2 && scores[2150] > maxScore {
			break
		}
		if step == limit-1 {
			return errors.New("TTS frame limit reached, split the input")
		}
		first := slices.Index(scores, maxScore)
		seen[first] = true
		frames = append(frames, g.frame(h, first, pred, next, pad))
		if len(frames) == 12 || step == 3 {
			g.top = mark
			if err = emit(v.decode(frames)); err != nil {
				return err
			}
			frames = frames[:0]
		}
		x = next
	}
	g.top = mark
	if len(frames) > 0 {
		return emit(v.decode(frames))
	}
	return nil
}
