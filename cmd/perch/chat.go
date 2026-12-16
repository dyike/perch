package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"unicode/utf8"

	"github.com/dyike/perch/internal/device"
	"github.com/dyike/perch/internal/model/qwen"
	tokenizer "github.com/dyike/perch/internal/tokenizer/qwen"
)

// predict 和 chat 共用生成循环，只有输入和输出的表示方式不同。
func generateIDs(m *qwen.Decoder, tokens []int, count int, emit func(int, int, float32) error) error {
	session := m.NewSession()
	for i := range count {
		scores, err := session.Advance(tokens)
		if err != nil {
			return err
		}
		best, err := qwen.Greedy(scores)
		if err != nil {
			return err
		}
		if err := emit(i+1, best, scores[best]); err != nil {
			return err
		}
		if best == m.EndToken() {
			break
		}
		tokens = []int{best}
	}
	return nil
}

// 等一整个 UTF-8 字符到齐再显示。触及生成上限时丢弃末尾不完整的字节。
func writePiece(out io.Writer, pending *string, piece string) error {
	*pending += piece
	for utf8.FullRuneInString(*pending) {
		r, n := utf8.DecodeRuneInString(*pending)
		if _, err := io.WriteString(out, string(r)); err != nil {
			return err
		}
		*pending = (*pending)[n:]
	}
	return nil
}

func runText(out io.Writer, command string, args []string) (err error) {
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	dir := flags.String("model", "", "Qwen2.5-0.5B-Instruct directory")
	prompt := flags.String("prompt", "", "input text")
	var count int
	var backend string
	if command == "chat" {
		flags.IntVar(&count, "tokens", 64, "maximum number of output tokens")
		flags.StringVar(&backend, "backend", "cpu", "matrix-vector backend: cpu or hip")
	}
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dir == "" || *prompt == "" || flags.NArg() != 0 {
		return fmt.Errorf("usage: perch %s -model DIR -prompt TEXT", command)
	}
	if command == "chat" && count <= 0 {
		return fmt.Errorf("-tokens must be positive")
	}
	t, err := tokenizer.Load(*dir)
	if err != nil {
		return err
	}
	if command == "tokenize" {
		ids := t.Encode(*prompt)
		text, err := t.Decode(ids)
		if err != nil {
			return err
		}
		_, err = fmt.Fprintf(out, "ids=%v\ntext=%q\n", ids, text)
		return err
	}
	ids, err := t.ChatPrompt(*prompt)
	if err != nil {
		return err
	}
	d, err := device.Open(backend)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, d.Close()) }()
	m, err := qwen.Load(d, *dir)
	if err != nil {
		return err
	}
	var pending string
	err = generateIDs(m, ids, count, func(_ int, id int, _ float32) error {
		if id == m.EndToken() {
			return nil
		}
		piece, err := t.Piece(id)
		if err != nil {
			return err
		}
		return writePiece(out, &pending, piece)
	})
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(out)
	return err
}
