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

const modelName = "qwen4-35b-a3b"

type generator interface {
	ChatIDs([]qwen4.Message) ([]int, error)
	Generate([]int, int, func(string) error) (qwen4.Result, error)
}

func prepare(m generator, messages []qwen4.Message, limit int) ([]int, int, error) {
	ids, err := m.ChatIDs(messages)
	if err != nil {
		return nil, 0, err
	}
	if len(ids) >= qwen4.MaxContext {
		return nil, 0, fmt.Errorf("输入占 %d tokens，上下文上限 %d，请缩短输入或清空历史", len(ids), qwen4.MaxContext)
	}
	return ids, min(limit, qwen4.MaxContext-len(ids)), nil
}

// 一个汉字可能横跨多个 token。等到字符完整后再发送，防止 JSON 编码引入乱码。
func streamText(ctx context.Context, m generator, ids []int, n int, send func(string) error) (qwen4.Result, error) {
	var pending string
	var text strings.Builder
	r, err := m.Generate(ids, n, func(piece string) error {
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
	})
	r.Text = text.String()
	return r, err
}

func interact(in io.Reader, out, log io.Writer, m generator, prompt string, limit int) error {
	var history []qwen4.Message
	ask := func(line string) error {
		messages := append(history, qwen4.Message{Role: "user", Content: line})
		ids, n, err := prepare(m, messages, limit)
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
		fmt.Fprintf(log, "输入 %d · 输出 %d · 首 token %.1f ms", len(ids), len(r.IDs), r.First.Seconds()*1000)
		fmt.Fprintf(log, " · 复用 %d · 新处理 %d", r.Cached, len(ids)-r.Cached)
		if r.Draft > 0 {
			fmt.Fprintf(log, " · MTP 预测 %d · 跳过 %d · 验证 %d · 接受 %d", r.Draft, r.Skipped, r.Draft-r.Skipped, r.Accepted)
			if r.Copied > 0 {
				fmt.Fprintf(log, " · 片段候选 %d", r.Copied)
			}
		}
		if r.Decode > 0 {
			fmt.Fprintf(log, " · 解码 %.1f tok/s", float64(len(r.IDs)-1)/r.Decode.Seconds())
		}
		if !r.Stopped {
			fmt.Fprint(log, " · 已达生成上限")
		}
		fmt.Fprintln(log)
		return nil
	}
	if prompt != "" {
		return ask(prompt)
	}
	fmt.Fprintln(log, "输入问题开始聊天，/clear 清空历史，/exit 退出")
	scan := bufio.NewScanner(in)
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
			fmt.Fprintln(log, "历史已清空")
		case "/exit", "/quit":
			return nil
		default:
			if err := ask(line); err != nil {
				fmt.Fprintln(log, err)
			}
		}
	}
}
