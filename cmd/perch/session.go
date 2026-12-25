package main

import (
	"bufio"
	"context"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"

	"github.com/dyike/perch/internal/model/qwen4"
)

// 允许长文本通过终端和 HTTP 输入。词元数在分词后另行检查。
const maxChatBytes = 32 << 20

const modelName = "qwen4-35b-a3b"
const flashModelName = "flash-next"

type generator interface {
	ChatIDs([]qwen4.Message) ([]int, error)
	Generate([]int, int, func(string) error) (qwen4.Result, error)
}

func prepare(m generator, messages []qwen4.Message, limit, window int) ([]int, int, error) {
	ids, err := m.ChatIDs(messages)
	if err != nil {
		return nil, 0, err
	}
	if len(ids) >= window {
		return nil, 0, fmt.Errorf("input uses %d tokens of a %d-token context window, shorten the prompt or clear history", len(ids), window)
	}
	return ids, min(limit, window-len(ids)), nil
}

// 一个汉字可能横跨多个 token。等到字符完整后再发送，防止 JSON 编码引入乱码。
func streamText(ctx context.Context, m generator, ids []int, n int, send func(string) error) (qwen4.Result, error) {
	if err := ctx.Err(); err != nil {
		return qwen4.Result{}, err
	}
	var pending string
	var text strings.Builder
	emit := func(piece string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		pending += piece
		end := 0
		for utf8.FullRuneInString(pending[end:]) {
			_, size := utf8.DecodeRuneInString(pending[end:])
			end += size
		}
		if end == 0 {
			return nil
		}
		chunk := strings.ToValidUTF8(pending[:end], "�")
		pending = pending[end:]
		text.WriteString(chunk)
		return send(chunk)
	}
	var r qwen4.Result
	var err error
	if b, ok := m.(*qwen4.Batcher); ok {
		r, err = b.GenerateContext(ctx, ids, n, emit)
	} else {
		r, err = m.Generate(ids, n, emit)
	}
	r.Text = text.String()
	return r, err
}

func interact(in io.Reader, out, log io.Writer, m generator, prompt string, limit, window int) error {
	var history []qwen4.Message
	ask := func(line string) error {
		messages := append(history, qwen4.Message{Role: "user", Content: line})
		ids, n, err := prepare(m, messages, limit, window)
		if err != nil {
			return err
		}
		r, err := streamText(context.Background(), m, ids, n, func(s string) error { _, err := io.WriteString(out, s); return err })
		fmt.Fprintln(out)
		if err != nil {
			return err
		}
		if r.Text != "" {
			history = append(messages, qwen4.Message{Role: "assistant", Content: r.Text})
		}
		fmt.Fprintf(log, "Input Tokens %d · Output Tokens %d · TTFT %.1f ms", len(ids), len(r.IDs), r.First.Seconds()*1000)
		fmt.Fprintf(log, " · Cached Tokens %d · Prefill Tokens %d", r.Cached, len(ids)-r.Cached)
		if r.SSDLoad > 0 {
			fmt.Fprintf(log, " · SSD restore %.1f ms", r.SSDLoad.Seconds()*1000)
		}
		if r.SSDSave > 0 {
			fmt.Fprintf(log, " · SSD save %.1f ms", r.SSDSave.Seconds()*1000)
		}
		if r.SSDError != nil {
			fmt.Fprintf(log, " · SSD cache warning %v", r.SSDError)
		}
		if r.Draft > 0 {
			draft := "MTP"
			if r.DFlash {
				draft = "DFlash2"
			}
			fmt.Fprintf(log, " · %s Drafted %d · Skipped %d · Verified %d · Accepted %d", draft, r.Draft, r.Skipped, r.Draft-r.Skipped, r.Accepted)
			if r.Copied > 0 {
				fmt.Fprintf(log, " · Copied %d", r.Copied)
			}
		}
		if r.Decode > 0 {
			fmt.Fprintf(log, " · Decode %.1f tok/s", float64(len(r.IDs)-1)/r.Decode.Seconds())
		}
		if !r.Stopped {
			if n == window-len(ids) {
				fmt.Fprintf(log, " · Context window full (%d tokens)", window)
			} else {
				fmt.Fprintf(log, " · Output limit reached (%d tokens)", n)
			}
		}
		fmt.Fprintln(log)
		return nil
	}
	if prompt != "" {
		return ask(prompt)
	}
	fmt.Fprintln(log, "Enter a prompt to chat. Use /clear to reset history or /exit to quit.")
	scan := bufio.NewScanner(in)
	scan.Buffer(nil, maxChatBytes)
	for {
		fmt.Fprint(log, ">>> ")
		if !scan.Scan() {
			return scan.Err()
		}
		line := strings.TrimSpace(scan.Text())
		switch line {
		case "":
			continue
		case "/clear":
			history = nil
			if cache, ok := m.(interface{ ClearPrefix() }); ok {
				cache.ClearPrefix()
			}
			fmt.Fprintln(log, "Chat history cleared.")
		case "/exit", "/quit":
			return nil
		default:
			if err := ask(line); err != nil {
				fmt.Fprintln(log, err)
			}
		}
	}
}
