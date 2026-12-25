package qwen4

import (
	"errors"
	"fmt"
	"slices"
	"strings"
)

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ChatIDs 实现固定 GGUF 的纯文本模板，关闭思考。控制标记直接使用词表 ID，
// 避免被普通文本分词器拆散，或让用户输入插入新的角色。
func (m *Model) ChatIDs(messages []Message) ([]int, error) {
	if len(messages) == 0 || messages[len(messages)-1].Role != "user" {
		return nil, fmt.Errorf("expected a final user message")
	}
	think, endThink := slices.Index(m.tokens, "<think>"), slices.Index(m.tokens, "</think>")
	if think < 0 || endThink < 0 {
		return nil, fmt.Errorf("missing thinking tokens")
	}
	const start, end = 248045, 248046
	nl, err := m.Prompt("\n")
	if err != nil {
		return nil, err
	}
	var ids []int
	for _, msg := range append([]Message{{"system", "Reasoning effort is set to off."}}, messages...) {
		if strings.TrimSpace(msg.Content) == "" {
			return nil, fmt.Errorf("empty %s message", msg.Role)
		}
		ids = append(ids, start)
		var text string
		switch msg.Role {
		case "system", "user":
			text = msg.Role + "\n" + msg.Content
		case "assistant":
			role, err := m.Encode("assistant\n")
			if err != nil {
				return nil, err
			}
			ids = append(ids, role...)
			ids = append(ids, think, endThink)
			text = strings.TrimSpace(msg.Content)
		default:
			return nil, fmt.Errorf("unsupported role %q", msg.Role)
		}
		part, err := m.Encode(text)
		if err != nil {
			return nil, err
		}
		ids = append(ids, part...)
		ids = append(ids, end, nl)
	}
	role, err := m.Encode("assistant\n")
	if err != nil {
		return nil, err
	}
	ids = append(ids, start)
	ids = append(ids, role...)
	return append(ids, think, endThink), nil
}

// Flash-Next and Dense27 use blank lines around the closing think marker
// and do not prepend the Qwen4 reasoning system message.
func (m *Model) chatNoThinking(messages []Message) ([]int, error) {
	if len(messages) == 0 || messages[len(messages)-1].Role != "user" {
		return nil, errors.New("expected a final user message")
	}
	nl, err := m.Prompt("\n")
	if err != nil {
		return nil, err
	}
	blank, err := m.Prompt("\n\n")
	if err != nil {
		return nil, err
	}
	assistant, err := m.Encode("assistant\n")
	if err != nil {
		return nil, err
	}
	start, end := slices.Index(m.tokens, "<|im_start|>"), slices.Index(m.tokens, "<|im_end|>")
	think, done := slices.Index(m.tokens, "<think>"), slices.Index(m.tokens, "</think>")
	if min(start, end, think, done) < 0 {
		return nil, errors.New("missing chat control tokens")
	}
	var ids []int
	for _, msg := range messages {
		if strings.TrimSpace(msg.Content) == "" {
			return nil, errors.New("empty chat message")
		}
		ids = append(ids, start)
		text := msg.Content
		switch msg.Role {
		case "system", "user":
			text = msg.Role + "\n" + text
		case "assistant":
			ids = append(ids, assistant...)
			ids = append(ids, think, blank, done, blank)
		default:
			return nil, errors.New("unsupported chat role")
		}
		part, err := m.Encode(text)
		if err != nil {
			return nil, err
		}
		ids = append(ids, part...)
		ids = append(ids, end, nl)
	}
	ids = append(ids, start)
	ids = append(ids, assistant...)
	return append(ids, think, blank, done, blank), nil
}
