package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/dyike/perch/internal/model/qwen4"
)

// Only the operator selects the directory. Each regular executable is one
// approved function. Arguments are JSON on stdin, never command-line flags.
type localLoop struct {
	ctx                           context.Context
	dir                           string
	model                         generator
	history                       []qwen4.Message
	lastText                      string
	remaining, window, extraInput int
}

func (l *localLoop) executable(name string) string {
	if !filepath.IsAbs(l.dir) || !toolName.MatchString(name) {
		return ""
	}
	path := filepath.Join(l.dir, name)
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
		return ""
	}
	return path
}

func (l *localLoop) execute(call functionCall) (string, error) {
	path := l.executable(call.Name)
	if path == "" {
		return "", errors.New("unregistered local function")
	}
	ctx, cancel := context.WithTimeout(l.ctx, 15*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, path)
	cmd.Dir = l.dir
	cmd.Env = []string{"PATH=/usr/bin:/bin", "LANG=C.UTF-8"}
	cmd.Stdin = strings.NewReader(call.Arguments + "\n")
	output, err := runBounded(cmd, 64<<10)
	if err != nil {
		return "", fmt.Errorf("local function %s failed: %w", call.Name, err)
	}
	text := strings.TrimSpace(string(output))
	if text == "" || !utf8.ValidString(text) || strings.ContainsRune(text, 0) || strings.Contains(text, "<|") {
		return "", errors.New("invalid local function output")
	}
	return text, nil
}

func (t toolSet) run(generate generateText, send func(string) error) (qwen4.Result, []functionCall, error) {
	l := t.local
	if l == nil || l.dir == "" {
		return t.runOnce(generate, send)
	}
	var total qwen4.Result
	for round := 0; ; round++ {
		r, calls, err := t.runOnce(generate, send)
		if err != nil {
			return total, nil, err
		}
		if round == 0 {
			total.First = r.First
			total.Cached = r.Cached
		}
		l.lastText = r.Text
		total.Text += r.Text
		total.IDs = append(total.IDs, r.IDs...)
		total.Draft += r.Draft
		total.Accepted += r.Accepted
		total.Skipped += r.Skipped
		total.Decode += r.Decode
		total.Stopped = r.Stopped
		l.remaining -= len(r.IDs)
		if len(calls) == 0 {
			return total, nil, nil
		}
		// Never partially execute a mixed batch and let a client run it again.
		for _, c := range calls {
			if l.executable(c.Name) == "" {
				return total, calls, nil
			}
		}
		if !r.Stopped || l.remaining <= 0 {
			total.Stopped = false
			return total, nil, nil
		}
		if round >= 4 || len(calls) > 8 {
			return total, nil, errors.New("local function execution limit reached")
		}
		var blocks []string
		for _, c := range calls {
			block, err := c.render()
			if err != nil {
				return total, nil, err
			}
			blocks = append(blocks, block)
		}
		l.history = append(l.history, qwen4.Message{Role: "assistant_call", Content: r.Text + strings.Join(blocks, "\n")})
		for _, c := range calls {
			output, err := l.execute(c)
			if err != nil {
				return total, nil, err
			}
			l.history = append(l.history, qwen4.Message{Role: "tool", Content: output})
		}
		// A required call has been satisfied. Let the model answer or call again.
		t.required = false
		input := append([]qwen4.Message{t.prompt()}, l.history...)
		ids, n, err := prepare(l.model, input, l.remaining, l.window)
		if err != nil {
			return total, nil, err
		}
		l.extraInput += len(ids)
		generate = func(emit func(string) error) (qwen4.Result, error) { return streamText(l.ctx, l.model, ids, n, emit) }
	}
}
