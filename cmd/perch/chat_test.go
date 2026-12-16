package main

import (
	"bytes"
	"os"
	"testing"
)

func TestWritePiece(t *testing.T) {
	var out bytes.Buffer
	var pending string
	for _, tc := range []struct{ piece, want string }{
		{"Hi \xf0\x9f", "Hi "}, {"\x91", "Hi "}, {"\x8b世\xe7", "Hi 👋世"}, {"\x95\x8c", "Hi 👋世界"},
	} {
		if err := writePiece(&out, &pending, tc.piece); err != nil {
			t.Fatal(err)
		}
		if out.String() != tc.want {
			t.Fatalf("got %q, want %q", out.String(), tc.want)
		}
	}
}

func TestChat(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	var out bytes.Buffer
	if err := runText(&out, "chat", []string{"-model", dir, "-prompt", "中国的首都是哪里？只回答城市名。", "-tokens", "16"}); err != nil {
		t.Fatal(err)
	}
	if out.String() != "北京\n" {
		t.Fatalf("got %q", out.String())
	}
}
