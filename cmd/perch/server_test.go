package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

type streamModel struct {
	messages []qwen4.Message
	limit    int
	stopped  bool
	fail     error
}

func (m *streamModel) ChatIDs(msg []qwen4.Message) ([]int, error) {
	m.messages = msg
	return []int{1, 2}, nil
}
func (m *streamModel) Generate(_ []int, n int, emit func(string) error) (qwen4.Result, error) {
	m.limit = n
	for _, s := range []string{"\xe5", "\x8c\x97", "京"} {
		if err := emit(s); err != nil {
			return qwen4.Result{}, err
		}
	}
	return qwen4.Result{IDs: []int{3, 4, 5}, Stopped: m.stopped}, m.fail
}
func postText(h http.Handler, path, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/"+path, strings.NewReader(body)))
	return w
}

func TestResponsesStream(t *testing.T) {
	m := &streamModel{stopped: true}
	h := api(flashModelName, m, 32, 64)
	w := postText(h, "responses", `{"model":"flash-next","instructions":"简短","input":[{"role":"user","content":"你好"},{"role":"assistant","type":"message","content":[{"type":"output_text","text":"您好"}]},{"role":"user","content":[{"type":"input_text","text":"首"},{"type":"input_text","text":"都"}]}],"stream":true,"max_output_tokens":8}`)
	if w.Code != 200 || !w.Flushed || w.Header().Get("Content-Type") != "text/event-stream" {
		t.Fatal(w.Code, w.Body.String())
	}
	want := []qwen4.Message{{Role: "system", Content: "简短"}, {Role: "user", Content: "你好"}, {Role: "assistant", Content: "您好"}, {Role: "user", Content: "首都"}}
	if m.limit != 8 || !slices.Equal(m.messages, want) {
		t.Fatal(m.limit, m.messages)
	}
	types := []string{"created", "in_progress", "output_item.added", "content_part.added", "output_text.delta", "output_text.delta", "output_text.done", "content_part.done", "output_item.done", "completed"}
	frames := strings.Split(strings.TrimSpace(w.Body.String()), "\n\n")
	if len(frames) != len(types) {
		t.Fatal(w.Body.String())
	}
	var text, id string
	for i, frame := range frames {
		header, data, ok := strings.Cut(frame, "\ndata: ")
		var ev struct {
			Type, Delta, Text string
			Seq               int `json:"sequence_number"`
			Response          struct {
				ID, Status, Model string
				Usage             struct {
					Total int `json:"total_tokens"`
				}
				Output []struct{ Content []struct{ Text string } }
			}
		}
		if !ok || json.Unmarshal([]byte(data), &ev) != nil || ev.Type != "response."+types[i] || header != "event: "+ev.Type || ev.Seq != i {
			t.Fatal(frame)
		}
		text += ev.Delta
		switch ev.Type {
		case "response.created":
			id = ev.Response.ID
		case "response.output_text.done":
			if ev.Text != "北京" || text != ev.Text {
				t.Fatal(frame, text)
			}
		case "response.completed":
			r := ev.Response
			if id == "" || r.ID != id || r.Status != "completed" || r.Model != flashModelName || r.Usage.Total != 5 || len(r.Output) != 1 || len(r.Output[0].Content) != 1 || r.Output[0].Content[0].Text != text {
				t.Fatal(frame)
			}
		}
	}
}
func TestStreamEndAndValidation(t *testing.T) {
	m := &streamModel{}
	h := api(flashModelName, m, 32, 5)
	const body = `{"model":"flash-next","input":"你好"}`
	w := postText(h, "responses", body)
	if m.limit != 3 || !strings.Contains(w.Body.String(), "event: response.incomplete\n") || !strings.Contains(w.Body.String(), `"reason":"max_output_tokens"`) {
		t.Fatal(w.Body.String())
	}
	m.fail = errors.New("decode failed")
	w = postText(h, "responses", body)
	if !strings.Contains(w.Body.String(), "event: response.failed\n") || strings.Contains(w.Body.String(), "response.completed") {
		t.Fatal(w.Body.String())
	}
	for _, fields := range []string{`"input":""`, `"input":"a","previous_response_id":"prior"`, `"input":"a","stream":false`, `"input":[{"role":"user","content":[{"type":"input_image"}]}]`, `"input":"a","max_output_tokens":0`, `"input":"a","tools":[{}]`} {
		w = postText(h, "responses", `{"model":"flash-next",`+fields+"}")
		if w.Code != 400 || w.Flushed {
			t.Fatal(fields, w.Code)
		}
	}
	if postText(h, "responses", `{"model":"qwen4-35b-a3b","input":"hello"}`).Code != 404 {
		t.Fatal("wrong model accepted")
	}
	w = httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("GET", "/v1/models", nil))
	if w.Code != 404 {
		t.Fatal(w.Code)
	}
}
