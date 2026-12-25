package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"io"
	"os"
	"strings"
	"time"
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
	var imgs []image.Image
	var tools toolSet
	waiting := false
	ask := func(line string) error {
		if strings.ContainsRune(line, 0) {
			return fmt.Errorf("unexpected NUL")
		}
		if prompt == "" && strings.HasPrefix(line, "/tools ") {
			if waiting {
				return fmt.Errorf("return a result with /tool or use /clear")
			}
			path := strings.TrimSpace(line[7:])
			if path == "off" {
				tools = toolSet{}
				return nil
			}
			path, err := configPath(os.Getenv("PERCH_INVOKE_DIR"), path)
			if err != nil {
				return err
			}
			data, err := os.ReadFile(path)
			if err != nil {
				return err
			}
			var raw []json.RawMessage
			if err := json.Unmarshal(data, &raw); err != nil {
				return err
			}
			parallel := false
			specs, err := parseTools(raw, nil, &parallel)
			if err != nil {
				return err
			}
			tools = specs
			fmt.Fprintf(log, "Loaded %d functions. Use /tool TEXT for manual results.\n", len(tools.specs))
			return nil
		}
		role := "user"
		if prompt == "" && strings.HasPrefix(line, "/tool ") {
			if !waiting {
				return fmt.Errorf("no pending tool call")
			}
			role = "tool"
			line = strings.TrimSpace(line[6:])
		} else if waiting {
			return fmt.Errorf("return a result with /tool or use /clear")
		}
		mediaStart := time.Now()
		current := imgs
		command, rest, _ := strings.Cut(line, " ")
		if prompt == "" && role == "user" && (command == "/image" || command == "/audio" || command == "/video") {
			path, text, _ := strings.Cut(strings.TrimSpace(rest), " ")
			path, err := configPath(os.Getenv("PERCH_INVOKE_DIR"), path)
			if err != nil {
				return err
			}
			data, err := localMedia(path)
			if err != nil {
				return err
			}
			req := textRequest{images: imgs}
			var content string
			if command == "/image" {
				content, err = req.addImage(data)
			} else {
				content, err = req.media(command[1:], data)
			}
			if err != nil {
				return err
			}
			current = req.images
			line = content + text
		}
		turn, err := attachImages(m, current)
		if err != nil {
			return err
		}
		mediaTime := time.Since(mediaStart)
		messages := append(history, qwen4.Message{Role: role, Content: line})
		input := messages
		if len(tools.specs) > 0 {
			input = append([]qwen4.Message{tools.prompt()}, messages...)
		}
		ids, n, err := prepare(turn, input, limit, window)
		if err != nil {
			return err
		}
		active := tools
		if dir := os.Getenv("PERCH_TOOL_DIR"); dir != "" && len(tools.specs) > 0 {
			active.local = &localLoop{ctx: context.Background(), dir: dir, model: turn, history: messages, remaining: n, window: window}
		}
		r, calls, err := active.run(func(send func(string) error) (qwen4.Result, error) {
			return streamText(context.Background(), turn, ids, n, send)
		}, func(s string) error { _, err := io.WriteString(out, s); return err })
		fmt.Fprintln(out)
		if err != nil {
			return err
		}
		extra := 0
		if active.local != nil {
			messages = active.local.history
			extra = active.local.extraInput
			r.Text = active.local.lastText
		}
		if len(calls) > 0 {
			block, err := calls[0].render()
			if err != nil {
				return err
			}
			if err := json.NewEncoder(out).Encode(calls[0]); err != nil {
				return err
			}
			fmt.Fprintln(log, "Waiting for /tool TEXT or /clear.")
			history = append(messages, qwen4.Message{Role: "assistant_call", Content: r.Text + block})
			imgs = current
			waiting = true
		} else if r.Text != "" {
			waiting = false
			imgs = current
			history = append(messages, qwen4.Message{Role: "assistant", Content: r.Text})
		}
		fmt.Fprintf(log, "Input Tokens %d · Output Tokens %d · TTFT %.1f ms", len(ids)+extra, len(r.IDs), r.First.Seconds()*1000)
		fmt.Fprintf(log, " · Cached Tokens %d · Prefill Tokens %d", r.Cached, len(ids)+extra-r.Cached)
		if len(current) > 0 || command == "/audio" {
			fmt.Fprintf(log, " · Media %.1f ms", mediaTime.Seconds()*1000)
		}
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
	fmt.Fprintln(log, "Enter a prompt or use /image, /audio, /video FILE TEXT, /tools FILE, /clear, /exit.")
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
			waiting = false
			imgs = nil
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
