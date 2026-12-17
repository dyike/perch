package qwen

import (
	"fmt"
	"regexp"
	"strings"
)

// Qwen4 使用字母与组合标记的分词边界，保留原始 Unicode 字节。
var split4 = regexp.MustCompile(`^(?:(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\p{Z}\t-\r\x{85}\p{L}\p{M}\p{N}]+[\r\n]*|` + space + `*[\r\n]+|` + space + `+)`)

// Qwen4Text 只处理普通文本，不展开对话模板或特殊控制标记。
type Qwen4Text struct {
	bpe   Tokenizer
	whole map[string]int
}

func NewQwen4Text(tokens, rules []string) (*Qwen4Text, error) {
	if len(rules) == 0 {
		return nil, fmt.Errorf("missing Qwen4 BPE rules")
	}
	enc := &Qwen4Text{whole: make(map[string]int, len(tokens))}
	vocab := make(map[string]int, len(tokens))
	table := alphabet()
	for id, token := range tokens {
		if strings.HasPrefix(token, "<|") && strings.HasSuffix(token, "|>") {
			continue
		}
		vocab[token] = id
		buf := make([]byte, 0, len(token))
		for _, r := range token {
			b, ok := table[r]
			if !ok {
				buf = nil
				break
			}
			buf = append(buf, b)
		}
		if len(buf) > 0 {
			enc.whole[string(buf)] = id
		}
	}
	for r, b := range table {
		id, ok := vocab[string(r)]
		if !ok {
			return nil, fmt.Errorf("missing byte %d", b)
		}
		enc.bpe.bytes[b] = id
	}
	enc.bpe.merges = make(map[pair]merge, len(rules))
	for rank, rule := range rules {
		a, b, ok := strings.Cut(rule, " ")
		l, okL := vocab[a]
		r, okR := vocab[b]
		id, okID := vocab[a+b]
		if !ok || !okL || !okR || !okID {
			return nil, fmt.Errorf("invalid Qwen4 merge %d", rank)
		}
		enc.bpe.merges[pair{l, r}] = merge{rank, id}
	}
	return enc, nil
}

func (t *Qwen4Text) Encode(text string) []int {
	var ids []int
	for len(text) > 0 {
		piece := nextPiece(text, split4)
		// Gufo 的 kQwen4 路径优先取完整词片，只有查不到才走合并表。
		if id, ok := t.whole[piece]; ok {
			ids = append(ids, id)
		} else {
			ids = t.bpe.piece(ids, piece)
		}
		text = text[len(piece):]
	}
	return ids
}
