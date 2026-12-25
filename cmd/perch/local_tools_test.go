package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

type localChat struct {
	fakeChat
	reply string
}

func (m *localChat) ChatIDs(messages []qwen4.Message) ([]int, error) {
	if last := messages[len(messages)-1]; last.Role == "tool" {
		m.reply = last.Content
	}
	return m.fakeChat.ChatIDs(messages)
}
func (m *localChat) Generate(ids []int, n int, send func(string) error) (qwen4.Result, error) {
	text := weatherXML
	if m.reply != "" {
		text = m.reply
	}
	return qwen4.Result{IDs: []int{1, 2}, Stopped: true}, send(text)
}

func TestLocalTools(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "weather"), []byte("#!/bin/sh\nread -r arg\n[ \"$arg\" = '{\"city\":\"北京\",\"days\":2}' ] || exit 1\necho 17C\n"), 0700); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PERCH_HTTP_TOOL_DIR", dir)
	for _, tc := range []struct{ route, body string }{
		{"responses", `"input":"天气","tools":[` + weatherTool + `]`},
		{"chat/completions", `"messages":[{"role":"user","content":"天气"}],"tools":[{"type":"function","function":` + weatherTool + `}]`},
	} {
		m := &localChat{fakeChat: fakeChat{length: 5}}
		w := postText(api(flashModelName, m, 64, 256), tc.route, `{"model":"flash-next","tool_choice":"required",`+tc.body+`}`)
		if w.Code != 200 || m.reply != "17C" || !strings.Contains(w.Body.String(), "17C") || len(m.turns) != 2 {
			t.Fatal(w.Body.String(), m.turns)
		}
	}
	loop := &localLoop{ctx: context.Background(), dir: dir}
	if err := os.Symlink(filepath.Join(dir, "weather"), filepath.Join(dir, "alias")); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"../weather", "alias", "/bin/sh", "unknown"} {
		if loop.executable(name) != "" {
			t.Fatal(name)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "large"), []byte("#!/bin/sh\nhead -c 70000 /dev/zero\n"), 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := loop.execute(functionCall{Name: "large", Arguments: "{}"}); err == nil {
		t.Fatal("accepted oversized output")
	}
}
