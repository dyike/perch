package main

import (
	"context"
	"errors"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

type fakeChat struct {
	turns  []int
	length int
}

func (m *fakeChat) ChatIDs(messages []qwen4.Message) ([]int, error) {
	m.turns = append(m.turns, len(messages))
	return make([]int, m.length), nil
}

func (m *fakeChat) Generate(ids []int, n int, emit func(string) error) (qwen4.Result, error) {
	for _, part := range []string{"\xe5", "\x8c\x97", "京\xe5"} {
		if err := emit(part); err != nil {
			return qwen4.Result{}, err
		}
	}
	return qwen4.Result{IDs: []int{1, 2, 3}, First: 7 * time.Millisecond, Decode: 20 * time.Millisecond, Draft: 2, Skipped: 1, Accepted: 1}, nil
}

func TestInteractiveHistory(t *testing.T) {
	m := &fakeChat{length: 5}
	in := strings.NewReader("一\n二\n/clear\n三\n/exit\n四\n")
	var out, log strings.Builder
	if err := interact(in, &out, &log, m, "", 3, qwen4.MaxContext); err != nil {
		t.Fatal(err)
	}
	for _, label := range []string{"Input Tokens 5 · Output Tokens 3 · TTFT 7.0 ms", "Cached Tokens 0 · Prefill Tokens 5", "MTP Drafted 2 · Skipped 1 · Verified 1 · Accepted 1", "Decode 100.0 tok/s", "Chat history cleared.", "Output limit reached (3 tokens)"} {
		if !strings.Contains(log.String(), label) {
			t.Fatalf("missing %q in %s", label, log.String())
		}
	}
	if out.String() != strings.Repeat("北京\n", 3) || len(m.turns) != 3 || m.turns[0] != 1 || m.turns[1] != 3 || m.turns[2] != 1 {
		t.Fatal(out.String(), m.turns)
	}
}

func TestChatLimitsAndCancellation(t *testing.T) {
	m := &fakeChat{length: qwen4.MaxContext - 1}
	ids, n, err := prepare(m, nil, 128, qwen4.MaxContext)
	if err != nil || n != 1 {
		t.Fatal(n, err)
	}
	m.length++
	if _, _, err := prepare(m, nil, 1, qwen4.MaxContext); err == nil {
		t.Fatal("accepted full context")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = streamText(ctx, m, ids, n, func(string) error { t.Fatal("sent after cancellation"); return nil })
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}

func TestChatAPI(t *testing.T) {
	handler := api(modelName, &fakeChat{length: 5}, 3, qwen4.MaxContext)
	for _, tc := range []struct {
		fields   string
		code     int
		contains string
	}{
		{`"stream":true`, 200, "data: [DONE]"},
		{`"stream":false`, 400, "stream=true"},
		{`"stream_options":{"include_usage":true}`, 200, `"total_tokens":8`},
		{`"max_tokens":0`, 400, "token limit"},
		{`"temperature":1`, 400, "greedy"},
	} {
		body := `{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好"}],` + tc.fields + "}"
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
		if w.Code != tc.code || !strings.Contains(w.Body.String(), tc.contains) || strings.Contains(w.Body.String(), "�") {
			t.Fatal(w.Code, w.Body.String())
		}
	}
}

func TestExtendedWindow(t *testing.T) {
	m := &fakeChat{length: 459}
	for _, tc := range []struct{ input, limit, window, want int }{
		{459, qwen4.MaxContext, qwen4.MaxContext, qwen4.MaxContext - 459},
		{459, 256, 32768, 256}, {16385, 100000, 32768, 16383}, {131072, 100000, 131073, 1},
	} {
		m.length = tc.input
		_, n, err := prepare(m, nil, tc.limit, tc.window)
		if err != nil || n != tc.want {
			t.Fatal(tc, n, err)
		}
	}
	m.length = 32768
	if _, _, err := prepare(m, nil, 100, 32768); err == nil {
		t.Fatal("accepted full custom context")
	}
	m.length = 32765
	var out, log strings.Builder
	if err := interact(strings.NewReader(strings.Repeat("a", 70000)+"\n/exit\n"), &out, &log, m, "", qwen4.MaxContext, 32768); err != nil || !strings.Contains(log.String(), "Context window full") {
		t.Fatal(log.String(), err)
	}
}

func TestExtendedHTTPWindow(t *testing.T) {
	m := &fakeChat{length: 32765}
	handler := api(modelName, m, qwen4.MaxContext, 32768)
	body := `{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"` + strings.Repeat("x", 70000) + `"}]}`
	for _, tc := range []struct{ input, status int }{{32765, 200}, {32768, 400}} {
		m.length = tc.input
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body)))
		if w.Code != tc.status {
			t.Fatal(w.Code, w.Body.String())
		}
		if w.Code == 200 && !strings.Contains(w.Body.String(), `"finish_reason":"length"`) {
			t.Fatal(w.Body.String())
		}
	}
}
