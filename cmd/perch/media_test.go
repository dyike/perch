package main

import (
	"encoding/base64"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

func TestMediaParts(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(name)
		}
	}
	dir := t.TempDir()
	for _, tc := range []struct{ file, part string }{
		{"sample.webp", `{"type":"image_url","image_url":{"url":"data:image/webp;base64,DATA"}}`},
		{"sample.mp4", `{"type":"input_video","video_url":"data:video/mp4;base64,DATA"}`},
		{"sample.mp4", `{"type":"video_url","video_url":{"url":"data:video/mp4;base64,DATA"}}`},
	} {
		path := filepath.Join(dir, tc.file)
		if _, err := os.Stat(path); os.IsNotExist(err) {
			args := []string{"-v", "error", "-f", "lavfi", "-i", "color=red:s=64x64:r=8:d=1"}
			if strings.HasSuffix(path, "webp") {
				args = append(args, "-frames:v", "1")
			}
			if out, err := exec.Command("ffmpeg", append(args, path)...).CombinedOutput(); err != nil {
				t.Fatalf("%s: %s", err, out)
			}
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var r textRequest
		content, err := r.textContent(json.RawMessage("["+strings.Replace(tc.part, "DATA", base64.StdEncoding.EncodeToString(data), 1)+"]"), "user")
		if err != nil || len(r.images) == 0 || len(r.images) != strings.Count(content, qwen4.ImageMarker) {
			t.Fatal(tc.file, content, len(r.images), err)
		}
		if strings.HasSuffix(path, "mp4") && len(r.images) != maxImages {
			t.Fatal(len(r.images))
		}
	}
	for _, raw := range []string{`[{"type":"video_url","video_url":{"url":"https://example.com/test.mp4"}}]`, `[{"type":"input_audio","input_audio":{"data":"!"}}]`} {
		var r textRequest
		if _, err := r.textContent([]byte(raw), "user"); err == nil {
			t.Fatal(raw)
		}
	}
}
