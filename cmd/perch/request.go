package main

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"strings"

	"github.com/dyike/perch/internal/model/qwen4"
)

type textRequest struct {
	ctx           context.Context
	images        []image.Image
	functions     toolSet
	ToolChoice    json.RawMessage `json:"tool_choice"`
	Parallel      *bool           `json:"parallel_tool_calls"`
	Model         string          `json:"model"`
	Stream        *bool           `json:"stream"`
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
	Calls     []toolCall      `json:"tool_calls"`
	ToolID    string          `json:"tool_call_id"`
	CallID    string          `json:"call_id"`
	Name      string          `json:"name"`
	Arguments string          `json:"arguments"`
	Output    json.RawMessage `json:"output"`
	Role      string          `json:"role"`
	Type      string          `json:"type"`
	Content   json.RawMessage `json:"content"`
}

func (req *textRequest) textContent(raw json.RawMessage, role string) (string, error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		if strings.ContainsRune(text, 0) {
			return "", errors.New("unexpected NUL in content")
		}
		return text, nil
	}
	var parts []struct {
		Type     string
		Text     string
		Audio    struct{ Data, Format string } `json:"input_audio"`
		AudioURL json.RawMessage               `json:"audio_url"`
		VideoURL json.RawMessage               `json:"video_url"`
		ImageURL json.RawMessage               `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return "", errors.New("expected text content")
	}
	var b strings.Builder
	for _, part := range parts {
		switch part.Type {
		case "text", "input_text", "output_text":
			if strings.ContainsRune(part.Text, 0) {
				return "", errors.New("unexpected NUL in content")
			}
			b.WriteString(part.Text)
		case "image_url", "input_image", "input_video", "video_url", "input_audio", "audio_url":
			if role != "user" {
				return "", errors.New("media requires user role")
			}
			kind, raw := "image", part.ImageURL
			var data []byte
			var err error
			switch part.Type {
			case "input_video", "video_url":
				kind, raw = "video", part.VideoURL
			case "input_audio":
				kind = "audio"
				data, err = base64.StdEncoding.DecodeString(part.Audio.Data)
			case "audio_url":
				kind, raw = "audio", part.AudioURL
			}
			if part.Type != "input_audio" {
				var url string
				if json.Unmarshal(raw, &url) != nil {
					var obj struct{ URL string }
					if json.Unmarshal(raw, &obj) != nil {
						return "", errors.New("expected inline media URL")
					}
					url = obj.URL
				}
				data, err = inlineMedia(url, kind)
			}
			if err != nil || len(data) == 0 {
				return "", errors.New("expected inline base64 media")
			}
			var content string
			if kind == "image" {
				content, err = req.addImage(data)
			} else {
				content, err = req.media(kind, data)
			}
			if err != nil {
				return "", err
			}
			b.WriteString(content)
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
	if req.PreviousResponseID != "" || req.N != nil && *req.N != 1 {
		return nil, 0, errors.New("expected one answer with full message history")
	}
	var messages []qwen4.Message
	var err error
	req.functions, err = parseTools(req.Tools, req.ToolChoice, req.Parallel)
	if err != nil {
		return nil, 0, err
	}
	if len(req.functions.specs) > 0 {
		messages = append(messages, req.functions.prompt())
	}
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
	pending := map[string]int{}
	var results []qwen4.Message
	for _, msg := range input {
		if responses && msg.Type == "function_call" {
			msg = inputMessage{Role: "assistant", Calls: []toolCall{{Type: "function", ID: msg.CallID, Function: functionCall{Name: msg.Name, Arguments: msg.Arguments}}}}
		} else if responses && msg.Type == "function_call_output" {
			msg = inputMessage{Role: "tool", ToolID: msg.CallID, Content: msg.Output}
		}
		if len(msg.Calls) > 0 {
			if msg.Role != "assistant" {
				return nil, 0, errors.New("tool_calls require assistant role")
			}
			var blocks []string
			if len(msg.Content) > 0 {
				text, err := req.textContent(msg.Content, msg.Role)
				if err != nil {
					return nil, 0, err
				}
				if text != "" {
					blocks = append(blocks, text)
				}
			}
			for _, call := range msg.Calls {
				if call.ID == "" || pending[call.ID] != 0 || call.Type != "function" {
					return nil, 0, errors.New("invalid function call id or type")
				}
				results = append(results, qwen4.Message{})
				pending[call.ID] = len(results)
				block, err := call.Function.render()
				if err != nil {
					return nil, 0, err
				}
				blocks = append(blocks, block)
			}
			messages = append(messages, qwen4.Message{Role: "assistant_call", Content: strings.Join(blocks, "\n")})
			continue
		}
		if msg.Role == "tool" {
			if pending[msg.ToolID] == 0 {
				return nil, 0, errors.New("unknown tool call id")
			}

		} else if len(pending) > 0 {
			return nil, 0, errors.New("missing tool result")
		}

		if msg.Type != "" && msg.Type != "message" {
			return nil, 0, fmt.Errorf("unsupported input type %q", msg.Type)
		}
		switch msg.Role {
		case "developer":
			msg.Role = "system"
		case "system", "user", "assistant", "tool":
		default:
			return nil, 0, fmt.Errorf("unsupported role %q", msg.Role)
		}
		text, err := req.textContent(msg.Content, msg.Role)
		if err != nil {
			return nil, 0, err
		}
		if strings.TrimSpace(text) == "" {
			return nil, 0, errors.New("empty text message")
		}
		message := qwen4.Message{Role: msg.Role, Content: text}
		if msg.Role == "tool" {
			// Qwen reads results in call order, even when the client completes them out of order.
			results[pending[msg.ToolID]-1] = message
			delete(pending, msg.ToolID)
			if len(pending) == 0 {
				messages = append(messages, results...)
				results = nil
			}
		} else {
			messages = append(messages, message)
		}
	}
	if len(input) == 0 || len(pending) > 0 || (messages[len(messages)-1].Role != "user" && messages[len(messages)-1].Role != "tool") {
		return nil, 0, errors.New("expected a final user message or matching tool results")
	}
	return messages, limit, nil
}
