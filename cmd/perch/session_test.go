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
	if err := interact(in, &out, &log, m, "", 3); err != nil {
		t.Fatal(err)
	}
	for _, label := range []string{"Input Tokens 5 · Output Tokens 3 · TTFT 7.0 ms", "Cached Tokens 0 · Prefill Tokens 5", "MTP Drafted 2 · Skipped 1 · Verified 1 · Accepted 1", "Decode 100.0 tok/s", "Chat history cleared."} {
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
	ids, n, err := prepare(m, nil, 128)
	if err != nil || n != 1 {
		t.Fatal(n, err)
	}
	m.length++
	if _, _, err := prepare(m, nil, 1); err == nil {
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
	handler := api(&fakeChat{length: 5}, 3)
	for _, tc := range []struct {
		fields   string
		code     int
		contains string
	}{
		{`"stream":true`, 200, "data: [DONE]"},
		{`"stream":false`, 200, `"content":"北京"`},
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
