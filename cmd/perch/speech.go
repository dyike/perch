package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/dyike/perch/internal/speech"
)

const asrName = "qwen3-asr"
const ttsName = "qwen3-tts"

func speechDir(tts bool) string {
	key, sub := "PERCH_ASR_DIR", "qwen3-asr-1.7b"
	if tts {
		key, sub = "PERCH_TTS_DIR", "qwen3-tts-customvoice"
	}
	if path := os.Getenv(key); path != "" {
		return path
	}
	return filepath.Join(os.Getenv("HOME"), "gufo/models", sub)
}

func decodeSpeech(ctx context.Context, path string) ([]float32, error) {
	if stat, err := os.Stat(path); err == nil && stat.Mode().IsRegular() {
		if f, err := os.Open(path); err == nil {
			samples := pcm16WAV(f, stat.Size())
			f.Close()
			if samples != nil {
				return samples, nil
			}
		}
	}
	return decodeWithFFmpeg(ctx, path)
}

func decodeWithFFmpeg(ctx context.Context, path string) ([]float32, error) {
	data, err := mediaCommand(ctx, path, "ffmpeg", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1")
	if err != nil || len(data) < 1600 {
		return nil, errors.New("expected decodable speech of at least 25 ms")
	}
	samples := make([]float32, len(data)/4)
	for i := range samples {
		v := math.Float32frombits(binary.LittleEndian.Uint32(data[i*4:]))
		if !(v >= -32 && v <= 32) {
			return nil, errors.New("invalid audio samples")
		}
		samples[i] = v
	}
	return samples, nil
}

func speechNeedsBuild() bool {
	lib, err := os.Stat("build/speech.so")
	if err != nil || lib.Size() == 0 {
		return true
	}
	for _, path := range []string{"scripts/build-speech", "internal/speech/ops.hip"} {
		if src, err := os.Stat(path); err == nil && src.ModTime().After(lib.ModTime()) {
			return true
		}
	}
	return false
}

// Chat sessions release ASR weights before image processing or LLM generation.
func transcribe(ctx context.Context, path string) (string, error) {
	samples, err := decodeSpeech(ctx, path)
	if err != nil {
		return "", err
	}
	if speechNeedsBuild() {
		build := exec.CommandContext(ctx, "./scripts/build-speech")
		build.Stderr = os.Stderr
		if err = build.Run(); err != nil {
			return "", err
		}
	}
	dir, err := configPath(os.Getenv("PERCH_INVOKE_DIR"), speechDir(false))
	if err != nil {
		return "", err
	}
	engine, err := speech.Open(dir, false)
	if err != nil {
		return "", err
	}
	defer engine.Close()
	r, err := engine.Transcribe(ctx, samples, "", "", nil)
	return r.Text, err
}

func wav(pcm []byte) []byte {
	data := make([]byte, 44+len(pcm))
	copy(data, "RIFF")
	copy(data[8:], "WAVEfmt ")
	copy(data[36:], "data")
	put := binary.LittleEndian.PutUint32
	put(data[4:], uint32(36+len(pcm)))
	put(data[16:], 16)
	put(data[20:], 0x10001)
	put(data[24:], 24000)
	put(data[28:], 48000)
	put(data[32:], 16<<16|2)
	put(data[40:], uint32(len(pcm)))
	copy(data[44:], pcm)
	return data
}

func encodeSpeech(ctx context.Context, pcm []byte, format string) ([]byte, error) {
	switch format {
	case "pcm":
		return pcm, nil
	case "wav":
		return wav(pcm), nil
	case "mp3":
		cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0", "-f", "mp3", "pipe:1")
		cmd.Stdin = bytes.NewReader(pcm)
		return runBounded(cmd, 16<<20)
	}
	return nil, errors.New("expected wav, pcm or mp3")
}

func runSpeech(command, name string, args []string) error {
	tts := name == ttsName
	flags := flag.NewFlagSet(command+" "+name, flag.ContinueOnError)
	dir := flags.String("dir", speechDir(tts), "local model directory")
	var addr, file, text, voice, language, out, instructions, prompt string
	if command == "serve" {
		flags.StringVar(&addr, "addr", "127.0.0.1:8080", "listen address")
	} else {
		flags.StringVar(&language, "language", "", "language name or code (default auto)")
		if tts {
			flags.StringVar(&text, "text", "", "text to speak (default interactive)")
			flags.StringVar(&voice, "voice", "vivian", "CustomVoice speaker")
			flags.StringVar(&instructions, "instructions", "", "style instructions")
			flags.StringVar(&out, "output", "speech.wav", "output .wav, .mp3, .pcm or - for streaming PCM")
		} else {
			flags.StringVar(&file, "audio", "", "audio file (default interactive)")
			flags.StringVar(&prompt, "prompt", "", "transcription context")
		}
	}
	if err := flags.Parse(args); err != nil {
		return err
	}
	if flags.NArg() != 0 {
		return errors.New("unexpected speech arguments")
	}
	resolve := func(p string) (string, error) { return configPath(os.Getenv("PERCH_INVOKE_DIR"), p) }
	path, err := resolve(*dir)
	if err != nil {
		return err
	}
	start := time.Now()
	engine, err := speech.Open(path, tts)
	if err != nil {
		return err
	}
	defer engine.Close()
	fmt.Fprintf(os.Stderr, "%s ready · HIP · %.2fs\n", name, time.Since(start).Seconds())
	if command == "serve" {
		ln, err := net.Listen("tcp", addr)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "Perch API http://%s/v1 · Press Ctrl+C to quit\n", ln.Addr())
		server := http.Server{Handler: speechAPI(name, engine), ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 60 * time.Second}
		return server.Serve(ln)
	}
	ctx := context.Background()
	interactive := file == "" && text == ""
	turn := 0
	run := func(line string) error {
		turn++
		start := time.Now()
		if !tts {
			input, err := resolve(line)
			if err != nil {
				return err
			}
			samples, err := decodeSpeech(ctx, input)
			if err != nil {
				return err
			}
			result, err := engine.Transcribe(ctx, samples, language, prompt, func(delta string) error { _, e := fmt.Print(delta); return e })
			fmt.Println()
			if err == nil {
				fmt.Fprintf(os.Stderr, "%s · %.2fs audio · %.3fs elapsed\n", result.Language, float64(len(samples))/16000, time.Since(start).Seconds())
			}
			return err
		}
		output, err := resolve(out)
		if err != nil {
			return err
		}
		ext := filepath.Ext(output)
		if interactive && turn > 1 {
			output = fmt.Sprintf("%s-%d%s", strings.TrimSuffix(output, ext), turn, ext)
		}
		var buf bytes.Buffer
		var sink io.Writer = &buf
		if out == "-" {
			sink = os.Stdout
		}
		err = engine.Synthesize(ctx, speech.Speech{Input: line, Voice: voice, Language: language, Instructions: instructions}, func(p []byte) error { _, e := sink.Write(p); return e })
		if err != nil || out == "-" {
			return err
		}
		data, err := encodeSpeech(ctx, buf.Bytes(), strings.TrimPrefix(strings.ToLower(ext), "."))
		if err != nil {
			return err
		}
		if err = os.WriteFile(output, data, 0644); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "%s · %.2fs audio · %.3fs elapsed\n", output, float64(buf.Len())/48000, time.Since(start).Seconds())
		return nil
	}
	if !interactive {
		return run(file + text)
	}
	what := "audio path"
	if tts {
		what = "text"
	}
	fmt.Fprintf(os.Stderr, "Enter %s or /exit.\n", what)
	scan := bufio.NewScanner(os.Stdin)
	for scan.Scan() {
		line := strings.TrimSpace(scan.Text())
		if line == "/exit" || line == "/quit" {
			return nil
		}
		if line != "" {
			if err := run(line); err != nil {
				fmt.Fprintln(os.Stderr, err)
			}
		}
	}
	return scan.Err()
}
