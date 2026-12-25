package speech

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode"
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

func (g *Engine) promptTokens(s Speech) ([]int, int) {
	var ids []int
	if s.Instructions != "" {
		ids = g.tok.Encode("<|im_start|>user\n" + s.Instructions + "<|im_end|>\n")
	}
	ids = append(ids, 151644, 77091, 198)
	role := len(ids)
	ids = append(ids, g.tok.Encode(s.Input)...)
	ids = append(ids, 151673, 151672, 151671)
	return ids, role
}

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
	ids, role := g.promptTokens(s)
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
	tokens := g.buf(15, 1)
	row := g.buf(1, 2048)
	scratch := g.top
	for j := range 15 {
		g.top = scratch
		p := strconv.Itoa(j)
		y := g.forward(d, g.fc(x, predictor+"small_to_mtp_projection"))
		logits := g.fc(y.rows(y.n-1, 1), predictor+"lm_head."+p)
		table := g.weight(predictor + "model.codec_embedding." + p + ".weight")
		if table.n != 2048 || table.k != 2048 || logits.k != 2048 {
			panic(errors.New("invalid code predictor dimensions"))
		}
		check(g.choose(logits.p, table.p, tokens.rows(j, 1).p, row.p, next.p))
		x = row
	}
	for j, id := range g.get(tokens) {
		frame[j+1] = int(id)
	}
	g.apply(next, pad, matrix{}, 0)
	return frame
}

// A single greedy decode may get stuck emitting silence at a full stop.
// Start a new utterance at unambiguous sentence ends. Keep closing quotes
// and punctuation together and avoid breaking decimals and domain names.
func speechParts(text string) []string {
	var parts []string
	start := 0
	boundary := false
	for i, r := range text {
		if boundary && !unicode.IsSpace(r) && !strings.ContainsRune("。！？!?….”’」』）》】)]", r) {
			if part := strings.TrimSpace(text[start:i]); part != "" {
				parts = append(parts, part)
			}
			start = i
			boundary = false
		}
		switch r {
		case '。', '！', '？', '\n':
			boundary = true
		case '!', '?', '.':
			if i+1 < len(text) && (text[i+1] == ' ' || text[i+1] == '\t') {
				boundary = boundary || r != '.' || !abbreviation(text[start:i])
			}
		}
	}
	if part := strings.TrimSpace(text[start:]); part != "" {
		parts = append(parts, part)
	}
	return parts
}

// Keep initials, common titles and abbreviations such as U.S. together.
func abbreviation(before string) bool {
	word := before[strings.LastIndexAny(before, " \n\t")+1:]
	switch strings.ToLower(word) {
	case "dr", "mr", "mrs", "ms", "prof", "e.g", "i.e":
		return true
	}
	for _, piece := range strings.Split(word, ".") {
		if len(piece) != 1 || !unicode.IsLetter(rune(piece[0])) {
			return false
		}
	}
	return true
}

// Synthesize streams mono 24 kHz signed little-endian PCM. A frame represents 80 ms.
func (g *Engine) Synthesize(ctx context.Context, s Speech, emit func([]byte) error) (err error) {
	g.mu.Lock()
	defer g.mu.Unlock()
	defer catch(&err)
	if g.h == 0 || !g.tts {
		return errors.New("expected TTS engine")
	}
	if strings.TrimSpace(s.Input) == "" || strings.Contains(s.Input+s.Instructions, "<|") {
		return errors.New("expected plain speech input")
	}
	parts := speechParts(s.Input)
	if len(parts) > 1 {
		if ids, _ := g.promptTokens(s); len(ids) > 768 {
			return errors.New("TTS input too long")
		}
	}
	for i, part := range parts {
		if err = ctx.Err(); err != nil {
			return err
		}
		if i != 0 {
			// Two 80 ms frames separate sentences without clipping either end.
			if err = emit(make([]byte, 2*2*samplesPerFrame)); err != nil {
				return err
			}
		}
		s.Input = part
		if err = g.synthesizePart(ctx, s, emit); err != nil {
			return err
		}
	}
	return nil
}

func (g *Engine) synthesizePart(ctx context.Context, s Speech, emit func([]byte) error) error {
	g.top = 0
	x, pad, err := g.prompt(s)
	if err != nil {
		return err
	}
	const limit = 1024
	talk := g.decoder("talker.model", 28, 2048, x.n+limit)
	pred := g.decoder(predictor+"model", 5, 1024, 16)
	v := g.newVocoder(limit)
	next := g.buf(1, 2048)
	mark := g.top
	var seen [2048]bool
	var frames []codes
	target := 1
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
		if len(frames) == target {
			g.top = mark
			if err = emit(v.decode(frames)); err != nil {
				return err
			}
			frames = frames[:0]
			// Grow batches only after the listener has built up a playback buffer.
			target = min(12, 1+step/2)
		}
		x = next
	}
	g.top = mark
	if len(frames) > 0 {
		return emit(v.decode(frames))
	}
	return nil
}
