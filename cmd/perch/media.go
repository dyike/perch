package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

type boundedOutput struct {
	buf   bytes.Buffer
	limit int
}

func (b *boundedOutput) Write(p []byte) (int, error) {
	if len(p) > b.limit-b.buf.Len() {
		return 0, errors.New("process output too large")
	}
	return b.buf.Write(p)
}

func runBounded(cmd *exec.Cmd, limit int) ([]byte, error) {
	out := boundedOutput{limit: limit}
	cmd.Stdout = &out
	cmd.WaitDelay = 2 * time.Second
	if err := cmd.Run(); err != nil {
		return nil, err
	}
	return out.buf.Bytes(), nil
}

func inlineMedia(url, kind string) ([]byte, error) {
	header, encoded, ok := strings.Cut(url, ",")
	if !ok || !strings.HasPrefix(header, "data:"+kind+"/") || !strings.HasSuffix(header, ";base64") {
		return nil, fmt.Errorf("expected inline base64 %s", kind)
	}
	return base64.StdEncoding.DecodeString(encoded)
}

// Pass only a seekable descriptor. Demuxers cannot fetch external files or URLs.
func mediaCommand(ctx context.Context, path, program string, args ...string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	opts := []string{"-v", "error", "-max_alloc", "134217728", "-protocol_whitelist", "fd", "-format_whitelist", "mov,matroska,webm,avi,ogg,mp3,wav,flac,aac,mpeg,mpegts,gif,webp_pipe,bmp_pipe,tiff_pipe,avif", "-fd", "3", "-i", "fd:"}
	cmd := exec.CommandContext(ctx, program, append(opts, args...)...)
	cmd.ExtraFiles = []*os.File{f}
	return runBounded(cmd, 64<<20)
}

func (r *textRequest) media(kind string, data []byte) (string, error) {
	ctx := r.ctx
	if ctx == nil {
		ctx = context.Background()
	}
	ctx, cancel := context.WithTimeout(ctx, 3*time.Minute)
	defer cancel()
	dir, err := os.MkdirTemp("", "perch-media-*")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(dir)
	path := filepath.Join(dir, "input")
	if err := os.WriteFile(path, data, 0600); err != nil {
		return "", err
	}
	if kind == "image" {
		frame, err := mediaCommand(ctx, path, "ffmpeg", "-frames:v", "1", "-vf", "scale=320:320:force_original_aspect_ratio=decrease", "-c:v", "png", "-f", "image2pipe", "pipe:1")
		if err != nil {
			return "", fmt.Errorf("unsupported image: %w", err)
		}
		img, err := decodeImage(frame)
		if err != nil {
			return "", err
		}
		r.images = append(r.images, img)
		return qwen4.ImageMarker, nil
	}
	var text strings.Builder
	audio := kind == "audio"
	if kind == "video" {
		remaining := maxImages - len(r.images)
		if remaining < 1 {
			return "", errors.New("no room for video frames")
		}
		meta, err := mediaCommand(ctx, path, "ffprobe", "-show_entries", "format=duration:stream=codec_type", "-of", "json")
		if err != nil {
			return "", fmt.Errorf("video probe failed: %w", err)
		}
		var info struct {
			Format  struct{ Duration string }
			Streams []struct {
				Kind string `json:"codec_type"`
			}
		}
		if err = json.Unmarshal(meta, &info); err != nil {
			return "", err
		}
		for _, s := range info.Streams {
			audio = audio || s.Kind == "audio"
		}
		duration, _ := strconv.ParseFloat(info.Format.Duration, 64)
		rate := 1.0
		if duration > 0 {
			rate = float64(remaining) / duration
		}
		filter := fmt.Sprintf("fps=%.9f:round=up,scale=320:320:force_original_aspect_ratio=decrease", rate)
		frames, err := mediaCommand(ctx, path, "ffmpeg", "-map", "0:v:0", "-vf", filter, "-frames:v", strconv.Itoa(remaining), "-c:v", "png", "-f", "image2pipe", "pipe:1")
		if err != nil || len(frames) == 0 {
			return "", errors.New("cannot decode video frames")
		}
		buf := bytes.NewReader(frames)
		for i := 0; buf.Len() > 0 && i < remaining; i++ {
			img, err := png.Decode(buf)
			if err != nil {
				return "", err
			}
			r.images = append(r.images, img)
			fmt.Fprintf(&text, "[Video frame %d] %s\n", i+1, qwen4.ImageMarker)
		}
	}
	if audio {
		speech, err := transcribe(ctx, path)
		if err != nil {
			return "", err
		}
		if strings.ContainsRune(speech, 0) {
			return "", errors.New("invalid transcript")
		}
		fmt.Fprintf(&text, "[Speech transcript]\n%s\n[End transcript]\n", speech)
	}
	return text.String(), nil
}
