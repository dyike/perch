package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

type chatRequest struct {
	Model               string          `json:"model"`
	Messages            []qwen4.Message `json:"messages"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Stream              bool            `json:"stream"`
	Temperature         float64         `json:"temperature"`
}

type object map[string]any

func serve(addr string, m generator, limit, window int) error {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Perch API http://%s/v1 · Press Ctrl+C to quit\n", ln.Addr())
	srv := http.Server{Handler: api(m, limit, window), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second}
	return srv.Serve(ln)
}

func api(m generator, limit, window int) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(object{"object": "list", "data": []object{{"id": modelName, "object": "model", "owned_by": "perch", "created": 0}}})
	})
	// 合批模式允许一个批次计算、一个批次等待。单请求模式仍独占工作区。
	capacity := 1
	if b, ok := m.(*qwen4.Batcher); ok {
		capacity = 2 * b.Capacity()
	}
	slot := make(chan struct{}, capacity)
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fail := func(status int, msg string) {
			w.WriteHeader(status)
			json.NewEncoder(w).Encode(object{"error": object{"message": msg, "type": http.StatusText(status)}})
		}
		var req chatRequest
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxChatBytes))
		if err := dec.Decode(&req); err != nil || dec.Decode(new(any)) != io.EOF {
			fail(400, "invalid or oversized JSON")
			return
		}
		if req.Model != modelName {
			fail(404, "expected model "+modelName)
			return
		}
		if req.Temperature != 0 {
			fail(400, "only greedy decoding (temperature=0) is supported")
			return
		}
		n := limit
		if req.MaxCompletionTokens != nil {
			n = *req.MaxCompletionTokens
		} else if req.MaxTokens != nil {
			n = *req.MaxTokens
		}
		if n < 1 || n > qwen4.MaxContext {
			fail(400, fmt.Sprintf("token limit must be between 1 and %d", qwen4.MaxContext))
			return
		}
		select {
		case slot <- struct{}{}:
			defer func() { <-slot }()
		default:
			fail(429, "GPU queue full, retry later")
			return
		}
		ids, n, err := prepare(m, req.Messages, n, window)
		if err != nil {
			fail(400, err.Error())
			return
		}
		now := time.Now()
		id := fmt.Sprintf("chatcmpl-%d", now.UnixNano())
		response := func(kind string, choice object) object {
			return object{"id": id, "created": now.Unix(), "model": modelName, "object": kind, "choices": []object{choice}}
		}
		controller := http.NewResponseController(w)
		defer controller.SetWriteDeadline(time.Time{})
		chunk := func(delta object, reason any) error {
			_ = controller.SetWriteDeadline(time.Now().Add(3 * time.Minute))
			data, err := json.Marshal(response("chat.completion.chunk", object{"index": 0, "delta": delta, "finish_reason": reason}))
			if err != nil {
				return err
			}
			if _, err = fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
				return err
			}
			return controller.Flush()
		}
		// 生成可以超过三分钟，单次网络写入仍有超时，防止慢客户端长期占用槽位。
		if req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			if err := chunk(object{"role": "assistant"}, nil); err != nil {
				return
			}
		}
		result, err := streamText(r.Context(), m, ids, n, func(s string) error {
			if !req.Stream {
				return nil
			}
			return chunk(object{"content": s}, nil)
		})
		if err != nil {
			if !req.Stream {
				fail(500, err.Error())
			} else {
				fmt.Fprintln(os.Stderr, "stream:", err)
			}
			return
		}
		if result.SSDError != nil {
			fmt.Fprintln(os.Stderr, "SSD cache warning", result.SSDError)
		}
		reason := "length"
		if result.Stopped {
			reason = "stop"
		}
		if req.Stream {
			if chunk(object{}, reason) == nil {
				fmt.Fprint(w, "data: [DONE]\n\n")
			}
			return
		}
		_ = controller.SetWriteDeadline(time.Now().Add(3 * time.Minute))
		body := response("chat.completion", object{"index": 0, "message": qwen4.Message{Role: "assistant", Content: result.Text}, "finish_reason": reason})
		body["usage"] = object{"prompt_tokens_details": object{"cached_tokens": result.Cached}, "prompt_tokens": len(ids), "completion_tokens": len(result.IDs), "total_tokens": len(ids) + len(result.IDs)}
		json.NewEncoder(w).Encode(body)
	})
	return mux
}
