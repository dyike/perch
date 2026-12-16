package main

import (
	"bytes"
	"testing"
)

func TestTinyGeneration(t *testing.T) {
	var out bytes.Buffer
	path := "../../examples/tiny/model.json"
	if err := generate(&out, nil, path, "ca", 5, true, "cpu"); err != nil {
		t.Fatal(err)
	}
	if got := out.String(); got != "bcabc\n" {
		t.Fatalf("generated %q", got)
	}
	if err := generate(&out, nil, path, "z", 1, true, "cpu"); err == nil {
		t.Fatal("accepted unknown token")
	}
}

func TestAttentionUsesPrefix(t *testing.T) {
	for _, tc := range []struct{ prompt, token, trace string }{
		{"ac", "a\n", "abc [1 0 0] -> a\n"},
		{"bc", "b\n", "abc [0 1 0] -> b\n"},
		{"c", "a\n", "abc [0 0 0] -> a\n"},
	} {
		var out, trace bytes.Buffer
		err := generate(&out, &trace, "../../examples/attention/model.json", tc.prompt, 1, true, "cpu")
		if err != nil {
			t.Fatal(err)
		}
		if out.String() != tc.token || trace.String() != tc.trace {
			t.Errorf("prompt %q: got %q, %q", tc.prompt, out.String(), trace.String())
		}
	}
}
