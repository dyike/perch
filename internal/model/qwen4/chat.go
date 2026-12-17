package qwen4

import (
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
