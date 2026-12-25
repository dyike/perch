package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/dyike/perch/internal/model/qwen4"
)

type textRequest struct {
	Model         string `json:"model"`
	Stream        *bool  `json:"stream"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	Temperature         float64           `json:"temperature"`
	Messages            []inputMessage    `json:"messages"`
	MaxTokens           *int              `json:"max_tokens"`
	MaxCompletionTokens *int              `json:"max_completion_tokens"`
	Input               json.RawMessage   `json:"input"`
	Instructions        string            `json:"instructions"`
	MaxOutputTokens     *int              `json:"max_output_tokens"`
	PreviousResponseID  string            `json:"previous_response_id"`
	Tools               []json.RawMessage `json:"tools"`
	N                   *int              `json:"n"`
}

type inputMessage struct {
	Role    string          `json:"role"`
	Type    string          `json:"type"`
	Content json.RawMessage `json:"content"`
}

func textContent(raw json.RawMessage) (string, error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return text, nil
	}
	var parts []struct {
		Type string
		Text string
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", errors.New("expected text content")
	}
	var b strings.Builder
	for _, part := range parts {
		switch part.Type {
		case "text", "input_text", "output_text":
			b.WriteString(part.Text)
		default:
			return "", fmt.Errorf("unsupported content type %q", part.Type)
		}
	}
	return b.String(), nil
}

func (req *textRequest) parse(responses bool, limit int) ([]qwen4.Message, int, error) {
	if req.Stream != nil && !*req.Stream {
		return nil, 0, errors.New("only stream=true is supported")
	}
	if req.Temperature != 0 {
		return nil, 0, errors.New("only greedy decoding (temperature=0) is supported")
	}
	if len(req.Tools) > 0 || req.PreviousResponseID != "" || req.N != nil && *req.N != 1 {
		return nil, 0, errors.New("expected one text answer with full history and no tools")
	}
	var messages []qwen4.Message
	input := req.Messages
	if responses {
		if req.MaxOutputTokens != nil {
			limit = *req.MaxOutputTokens
		}
		if req.Instructions != "" {
			messages = append(messages, qwen4.Message{Role: "system", Content: req.Instructions})
		}
		input = nil
		if len(req.Input) > 0 && req.Input[0] == '"' {
			input = []inputMessage{{Role: "user", Content: req.Input}}
		} else if err := json.Unmarshal(req.Input, &input); err != nil {
			return nil, 0, errors.New("expected input text or a message array")
		}
	} else if req.MaxCompletionTokens != nil {
		limit = *req.MaxCompletionTokens
	} else if req.MaxTokens != nil {
		limit = *req.MaxTokens
	}
	if limit < 1 || limit > qwen4.MaxContext {
		return nil, 0, fmt.Errorf("token limit must be between 1 and %d", qwen4.MaxContext)
	}
	for _, msg := range input {
		if msg.Type != "" && msg.Type != "message" {
			return nil, 0, fmt.Errorf("unsupported input type %q", msg.Type)
		}
		switch msg.Role {
		case "developer":
			msg.Role = "system"
		case "system", "user", "assistant":
		default:
			return nil, 0, fmt.Errorf("unsupported role %q", msg.Role)
		}
		text, err := textContent(msg.Content)
		if err != nil {
			return nil, 0, err
		}
		if strings.TrimSpace(text) == "" {
			return nil, 0, errors.New("empty text message")
		}
		messages = append(messages, qwen4.Message{Role: msg.Role, Content: text})
	}
	if len(input) == 0 || input[len(input)-1].Role != "user" {
		return nil, 0, errors.New("expected a final user message")
	}
	return messages, limit, nil
}
