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

// ChatIDs 实现固定 GGUF 的对话模板，关闭思考。控制标记直接使用词表 ID，
// 避免被普通文本分词器拆散，或让用户输入插入新的角色。
func (m *Model) ChatIDs(messages []Message) ([]int, error) {
	if len(messages) == 0 || (messages[len(messages)-1].Role != "user" && messages[len(messages)-1].Role != "tool") {
		return nil, fmt.Errorf("expected a final user message or tool result")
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
	system := "Reasoning effort is set to off."
	if messages[0].Role == "tools" {
		system += "\n\n" + messages[0].Content
		messages = messages[1:]
		messages = append([]Message{{"tools", system}}, messages...)
	} else {
		messages = append([]Message{{"system", system}}, messages...)
	}
	for _, msg := range messages {
		if strings.TrimSpace(msg.Content) == "" {
			return nil, fmt.Errorf("empty %s message", msg.Role)
		}
		ids = append(ids, start)
		var text string
		switch msg.Role {
		case "system", "user":
			text = msg.Role + "\n" + msg.Content
		case "tools":
			text = "system\n" + msg.Content
		case "tool":
			text = "tool\n" + msg.Content + "\n"
		case "assistant", "assistant_call":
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
		part, err := m.messageTokens(text, msg.Role)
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
	if len(messages) == 0 || (messages[len(messages)-1].Role != "user" && messages[len(messages)-1].Role != "tool") {
		return nil, errors.New("expected a final user message or tool result")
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
		case "tools":
			text = "system\n" + msg.Content
		case "tool":
			if len(m.tokens) <= 248067 || m.tokens[248066] != "<tool_response>" || m.tokens[248067] != "</tool_response>" {
				return nil, errors.New("missing tool response tokens")
			}
			user, err := m.Encode("user\n")
			if err != nil {
				return nil, err
			}
			result, err := m.Encode("\n" + msg.Content + "\n")
			if err != nil {
				return nil, err
			}
			ids = append(ids, user...)
			ids = append(ids, 248066)
			ids = append(ids, result...)
			ids = append(ids, 248067, end, nl)
			continue
		case "assistant", "assistant_call":
			ids = append(ids, assistant...)
			ids = append(ids, think, blank, done, blank)
		default:
			return nil, errors.New("unsupported chat role")
		}
		part, err := m.messageTokens(text, msg.Role)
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

func (m *Model) messageTokens(text, role string) ([]int, error) {
	if role == "assistant_call" || role == "tools" {
		return m.toolTokens(text)
	}
	if role != "user" || !strings.Contains(text, ImageMarker) {
		return m.Encode(text)
	}
	var ids []int
	for i, part := range strings.Split(text, ImageMarker) {
		if i > 0 {
			ids = append(ids, imagePad)
		}
		if part == "" {
			continue
		}
		tokens, err := m.Encode(part)
		if err != nil {
			return nil, err
		}
		ids = append(ids, tokens...)
	}
	return ids, nil
}

// Only template-generated messages may encode function control tokens.
func (m *Model) toolTokens(text string) ([]int, error) {
	var ids []int
	for len(text) > 0 {
		end, token, size := len(text), 0, 0
		for _, id := range []int{248058, 248059} {
			if id >= len(m.tokens) || m.tokens[id] == "" {
				return nil, errors.New("missing tool tokens")
			}
			marker := m.tokens[id]
			if i := strings.Index(text, marker); i >= 0 && i < end {
				end, token, size = i, id, len(marker)
			}
		}
		if end > 0 {
			part, err := m.Encode(text[:end])
			if err != nil {
				return nil, err
			}
			ids = append(ids, part...)
		}
		if size > 0 {
			ids = append(ids, token)
		}
		text = text[end+size:]
	}
	return ids, nil
}
