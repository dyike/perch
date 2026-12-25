// Package qwen implements the byte-level BPE used by Qwen2.5-0.5B-Instruct.
package qwen

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
)

type addedToken struct {
	ID      int
	Content string
}

type Tokenizer struct {
	bytes   [256]int
	merges  map[pair]merge
	pieces  []string
	added   map[string]int
	markers *regexp.Regexp
}

// GPT-2 的字节字母表用可打印字符表示每个字节，例如空格在词表中写成 Ġ。
func alphabet() map[rune]byte {
	table := make(map[rune]byte, 256)
	next := rune(256)
	for i := range 256 {
		r := rune(i)
		if i < 33 || i > 126 && i < 161 || i == 173 {
			r = next
			next++
		}
		table[r] = byte(i)
	}
	return table
}

const pattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`

// Go 正则不支持负向前瞻。最后两个空白分支合并，剩下的一个空白在 encodeText 里处理。
const space = `[\p{Z}\t-\r\x{85}]`

var split = regexp.MustCompile(`^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\p{Z}\t-\r\x{85}\p{L}\p{N}]+[\r\n]*|` + space + `*[\r\n]+|` + space + `+)`)

func Load(dir string) (*Tokenizer, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	var spec struct {
		Normalizer struct{ Type string }
		Pre        struct {
			Stages []struct {
				Type    string
				Pattern struct{ Regex string }
			} `json:"pretokenizers"`
		} `json:"pre_tokenizer"`
		Model struct {
			Type   string
			Vocab  map[string]int
			Merges []string
		}
		Added []addedToken `json:"added_tokens"`
	}
	if err := json.Unmarshal(raw, &spec); err != nil {
		return nil, err
	}
	if spec.Model.Type != "BPE" || spec.Normalizer.Type != "NFC" || len(spec.Pre.Stages) != 2 || spec.Pre.Stages[0].Pattern.Regex != pattern || spec.Pre.Stages[1].Type != "ByteLevel" {
		return nil, fmt.Errorf("expected Qwen2.5 NFC byte-level BPE")
	}
	return newTokenizer(spec.Model.Vocab, spec.Model.Merges, spec.Added)
}

// LoadSpeech reads the split byte-BPE files in the ASR and CustomVoice checkpoints.
func LoadSpeech(dir string) (*Tokenizer, error) {
	var vocab map[string]int
	var cfg struct {
		Added map[int]addedToken `json:"added_tokens_decoder"`
	}
	for file, out := range map[string]any{"vocab.json": &vocab, "tokenizer_config.json": &cfg} {
		data, err := os.ReadFile(filepath.Join(dir, file))
		if err != nil {
			return nil, err
		}
		if err = json.Unmarshal(data, out); err != nil {
			return nil, err
		}
	}
	var added []addedToken
	for id, a := range cfg.Added {
		a.ID = id
		added = append(added, a)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "merges.txt"))
	if err != nil {
		return nil, err
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if strings.HasPrefix(lines[0], "#version:") {
		lines = lines[1:]
	}
	return newTokenizer(vocab, lines, added)
}

func newTokenizer(vocab map[string]int, rules []string, added []addedToken) (*Tokenizer, error) {
	var err error
	t := &Tokenizer{pieces: make([]string, len(vocab)+len(added)), merges: make(map[pair]merge, len(rules)), added: make(map[string]int)}
	table := alphabet()
	for r, b := range table {
		id, ok := vocab[string(r)]
		if !ok {
			return nil, fmt.Errorf("missing byte %d", b)
		}
		t.bytes[b] = id
	}
	for word, id := range vocab {
		if id < 0 || id >= len(vocab) || word == "" || t.pieces[id] != "" {
			return nil, fmt.Errorf("invalid vocabulary ID %d", id)
		}
		buf := make([]byte, 0, len(word))
		for _, r := range word {
			b, ok := table[r]
			if !ok {
				return nil, fmt.Errorf("unknown byte symbol %q", r)
			}
			buf = append(buf, b)
		}
		t.pieces[id] = string(buf)
	}
	for rank, rule := range rules {
		a, b, ok := strings.Cut(rule, " ")
		l, okL := vocab[a]
		r, okR := vocab[b]
		id, okID := vocab[a+b]
		if !ok || !okL || !okR || !okID {
			return nil, fmt.Errorf("invalid BPE rule %d", rank)
		}
		t.merges[pair{l, r}] = merge{rank, id}
	}
	var names []string
	for _, a := range added {
		if a.ID < len(vocab) || a.ID >= len(t.pieces) || a.Content == "" || t.pieces[a.ID] != "" {
			return nil, fmt.Errorf("invalid added token %d", a.ID)
		}
		t.added[a.Content] = a.ID
		t.pieces[a.ID] = a.Content
		names = append(names, regexp.QuoteMeta(a.Content))
	}
	if len(names) == 0 {
		return nil, fmt.Errorf("missing Qwen control tokens")
	}
	t.markers, err = regexp.Compile(strings.Join(names, "|"))
	if err != nil {
		return nil, fmt.Errorf("added tokens: %w", err)
	}
	t.markers.Longest()
	return t, nil
}

func nextPiece(text string, split *regexp.Regexp) string {
	piece := split.FindString(text)
	if piece == "" {
		_, size := utf8.DecodeRuneInString(text)
		return text[:size]
	}
	if len(piece) < len(text) && strings.TrimSpace(piece) == "" && !strings.ContainsAny(piece, "\r\n") {
		_, size := utf8.DecodeLastRuneInString(piece)
		if len(piece) > size {
			piece = piece[:len(piece)-size]
		}
	}
	return piece
}

func (t *Tokenizer) encodeText(ids []int, text string) []int {
	text = norm.NFC.String(text)
	for len(text) > 0 {
		piece := nextPiece(text, split)
		ids = t.piece(ids, piece)
		text = text[len(piece):]
	}
	return ids
}

// Encode 优先识别特殊标记，普通文字按预分词边界分别合并。
func (t *Tokenizer) Encode(text string) []int {
	var ids []int
	start := 0
	for _, span := range t.markers.FindAllStringIndex(text, -1) {
		ids = t.encodeText(ids, text[start:span[0]])
		ids = append(ids, t.added[text[span[0]:span[1]]])
		start = span[1]
	}
	return t.encodeText(ids, text[start:])
}

// Piece 返回原始字节，一个 token 可能只覆盖半个 UTF-8 字符。
func (t *Tokenizer) Piece(id int) (string, error) {
	if id < 0 || id >= len(t.pieces) {
		return "", fmt.Errorf("unknown token ID %d", id)
	}
	return t.pieces[id], nil
}

func (t *Tokenizer) Decode(ids []int) (string, error) {
	var out strings.Builder
	for _, id := range ids {
		piece, err := t.Piece(id)
		if err != nil {
			return "", err
		}
		out.WriteString(piece)
	}
	return strings.ToValidUTF8(out.String(), "�"), nil
}

// ChatPrompt 对应固定版本 tokenizer_config.json 的无工具、单轮对话模板。
// 分开编码角色和正文，避免用户正文中的控制标记改变对话边界。
func (t *Tokenizer) ChatPrompt(text string) ([]int, error) {
	start, ok1 := t.added["<|im_start|>"]
	end, ok2 := t.added["<|im_end|>"]
	if !ok1 || !ok2 {
		return nil, fmt.Errorf("missing chat markers")
	}
	const system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
	ids := t.encodeText([]int{start}, "system\n"+system)
	ids = t.encodeText(append(ids, end), "\n")
	ids = t.encodeText(append(ids, start), "user\n"+text)
	ids = t.encodeText(append(ids, end), "\n")
	return t.encodeText(append(ids, start), "assistant\n"), nil
}
