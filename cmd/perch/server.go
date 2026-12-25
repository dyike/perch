package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

type object map[string]any

func serve(addr, modelName string, m generator, limit, window int) error {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Perch API http://%s/v1 · Press Ctrl+C to quit\n", ln.Addr())
	srv := http.Server{Handler: api(modelName, m, limit, window), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 30 * time.Second}
	return srv.Serve(ln)
}

func api(modelName string, m generator, limit, window int) http.Handler {
	mux := http.NewServeMux()
	// 合批模式允许一个批次计算、一个批次等待。单请求模式仍独占工作区。
	capacity := 1
	if b, ok := m.(*qwen4.Batcher); ok {
		capacity = 2 * b.Capacity()
	}
	slot := make(chan struct{}, capacity)
	handle := func(responses bool) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			fail := func(code int, err error) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(code)
				json.NewEncoder(w).Encode(object{"error": object{"message": err.Error(), "type": http.StatusText(code)}})
			}
			req := textRequest{ctx: r.Context()}
			dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, maxChatBytes))
			if err := dec.Decode(&req); err != nil || dec.Decode(new(any)) != io.EOF {
				fail(400, errors.New("invalid or oversized JSON"))
				return
			}
			if req.Model != modelName {
				fail(404, fmt.Errorf("expected model %s", modelName))
				return
			}
			select {
			case slot <- struct{}{}:
				defer func() { <-slot }()
			default:
				fail(429, errors.New("GPU queue full, retry later"))
				return
			}
			messages, n, err := req.parse(responses, limit)
			if err != nil {
				fail(400, err)
				return
			}
			turn, err := attachImages(m, req.images)
			if err != nil {
				fail(400, err)
				return
			}
			ids, n, err := prepare(turn, messages, n, window)
			if err != nil {
				fail(400, err)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("X-Accel-Buffering", "no")
			if dir := os.Getenv("PERCH_HTTP_TOOL_DIR"); dir != "" && len(req.functions.specs) > 0 {
				req.functions.local = &localLoop{ctx: r.Context(), dir: dir, model: turn, history: messages[1:], remaining: n, window: window}
			}
			stream := &eventStream{tools: req.functions, w: w, ctrl: http.NewResponseController(w), model: modelName, now: time.Now()}
			defer stream.ctrl.SetWriteDeadline(time.Time{})
			generate := func(send func(string) error) (qwen4.Result, error) {
				result, err := streamText(r.Context(), turn, ids, n, send)
				if result.SSDError != nil {
					fmt.Fprintln(os.Stderr, "SSD cache warning", result.SSDError)
				}
				return result, err
			}
			if responses {
				err = stream.responses(generate, len(ids))
			} else {
				err = stream.chat(generate, len(ids), req.StreamOptions.IncludeUsage)
			}
			if err != nil && r.Context().Err() == nil {
				fmt.Fprintln(os.Stderr, "stream:", err)
			}
		}
	}
	mux.HandleFunc("POST /v1/chat/completions", handle(false))
	mux.HandleFunc("POST /v1/responses", handle(true))
	return mux
}
