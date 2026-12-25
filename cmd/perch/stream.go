package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

type generateText func(func(string) error) (qwen4.Result, error)

type eventStream struct {
	w     http.ResponseWriter
	ctrl  *http.ResponseController
	model string
	now   time.Time
	seq   int
}

// Bound each write separately so long generations can keep streaming.
func (s *eventStream) write(event string, data object) error {
	_ = s.ctrl.SetWriteDeadline(time.Now().Add(3 * time.Minute))
	prefix := ""
	if event != "" {
		data["type"] = event
		data["sequence_number"] = s.seq
		s.seq++
		prefix = "event: " + event + "\n"
	}
	payload := []byte("[DONE]")
	if data != nil {
		var err error
		payload, err = json.Marshal(data)
		if err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(s.w, "%sdata: %s\n\n", prefix, payload); err != nil {
		return err
	}
	return s.ctrl.Flush()
}

func (s *eventStream) chat(generate generateText, input int, usage bool) error {
	id := fmt.Sprintf("chatcmpl-%d", s.now.UnixNano())
	chunk := func(delta object, reason any, stats object) error {
		choices := []object{}
		if delta != nil {
			choices = append(choices, object{"index": 0, "delta": delta, "finish_reason": reason})
		}
		data := object{"id": id, "model": s.model, "created": s.now.Unix(), "object": "chat.completion.chunk", "choices": choices}
		if usage {
			data["usage"] = stats
		}
		return s.write("", data)
	}
	if err := chunk(object{"role": "assistant"}, nil, nil); err != nil {
		return err
	}
	r, err := generate(func(text string) error { return chunk(object{"content": text}, nil, nil) })
	if err != nil {
		_ = s.write("", object{"error": object{"type": "server_error", "message": err.Error()}})
		return err
	}
	reason := "length"
	if r.Stopped {
		reason = "stop"
	}
	if err := chunk(object{}, reason, nil); err != nil {
		return err
	}
	if usage {
		stats := object{"prompt_tokens": input, "completion_tokens": len(r.IDs), "total_tokens": input + len(r.IDs),
			"prompt_tokens_details": object{"cached_tokens": r.Cached}}
		if err := chunk(nil, nil, stats); err != nil {
			return err
		}
	}
	return s.write("", nil)
}

func (s *eventStream) responses(generate generateText, input int) error {
	id := fmt.Sprintf("resp_%d", s.now.UnixNano())
	itemID := fmt.Sprintf("msg_%d", s.now.UnixNano())
	response := object{"id": id, "object": "response", "created_at": s.now.Unix(), "model": s.model,
		"status": "in_progress", "output": []object{}, "error": nil, "incomplete_details": nil, "usage": nil,
		"store": false, "parallel_tool_calls": false, "tools": []object{}, "tool_choice": "none",
		"temperature": 0, "top_p": 1}
	item := object{"id": itemID, "type": "message", "role": "assistant", "status": "in_progress", "content": []object{}}
	part := object{"type": "output_text", "text": "", "annotations": []object{}, "logprobs": []object{}}
	sendResponse := func(event string) error { return s.write("response."+event, object{"response": response}) }
	sendItem := func(event string) error {
		return s.write("response.output_item."+event, object{"output_index": 0, "item": item})
	}
	sendText := func(event string, fields object) error {
		fields["output_index"] = 0
		fields["content_index"] = 0
		fields["item_id"] = itemID
		return s.write("response."+event, fields)
	}
	if err := sendResponse("created"); err != nil {
		return err
	}
	if err := sendResponse("in_progress"); err != nil {
		return err
	}
	if err := sendItem("added"); err != nil {
		return err
	}
	if err := sendText("content_part.added", object{"part": part}); err != nil {
		return err
	}
	r, err := generate(func(text string) error {
		return sendText("output_text.delta", object{"delta": text, "logprobs": []object{}})
	})
	if err != nil {
		response["status"] = "failed"
		response["error"] = object{"code": "server_error", "message": err.Error()}
		_ = sendResponse("failed")
		return err
	}
	if err := sendText("output_text.done", object{"text": r.Text, "logprobs": []object{}}); err != nil {
		return err
	}
	part["text"] = r.Text
	if err := sendText("content_part.done", object{"part": part}); err != nil {
		return err
	}
	status := "completed"
	if !r.Stopped {
		status = "incomplete"
		response["incomplete_details"] = object{"reason": "max_output_tokens"}
	}
	item["content"] = []object{part}
	item["status"] = status
	if err := sendItem("done"); err != nil {
		return err
	}
	response["status"] = status
	response["output"] = []object{item}
	response["usage"] = object{"input_tokens": input,
		"input_tokens_details": object{"cached_tokens": r.Cached}, "output_tokens": len(r.IDs),
		"output_tokens_details": object{"reasoning_tokens": 0}, "total_tokens": input + len(r.IDs)}
	return sendResponse(status)
}
