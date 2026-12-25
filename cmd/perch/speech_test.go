package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"mime/multipart"
	"net/http/httptest"
	"os/exec"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/speech"
)

type speechStub struct{}

func (speechStub) Transcribe(ctx context.Context, samples []float32, language, prompt string, emit func(string) error) (speech.Transcript, error) {
	r := speech.Transcript{Text: "测试", Language: "Chinese"}
	if emit != nil {
		return r, emit(r.Text)
	}
	return r, nil
}
func (speechStub) Synthesize(ctx context.Context, req speech.Speech, emit func([]byte) error) error {
	if req.Input != "测试" {
		return io.ErrUnexpectedEOF
	}
	if err := emit([]byte{1, 2}); err != nil {
		return err
	}
	return emit([]byte{3, 4})
}
func TestSpeechHTTP(t *testing.T) {
	handler := speechAPI(ttsName, speechStub{})
	for _, tc := range []struct {
		fields string
		code   int
		want   string
	}{
		{`"response_format":"wav"`, 200, "RIFF"},
		{`"response_format":"pcm"`, 200, "\x01\x02\x03\x04"},
		{`"stream_format":"sse"`, 200, "event: speech.audio.done"},
		{`"response_format":"unknown"`, 400, "error"},
		{`"speed":2`, 400, "error"},
	} {
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, httptest.NewRequest("POST", "/v1/audio/speech", strings.NewReader(`{"model":"qwen3-tts","input":"测试",`+tc.fields+`}`)))
		if w.Code != tc.code || !strings.Contains(w.Body.String(), tc.want) {
			t.Fatal(w.Code, w.Body)
		}
		if tc.want == "RIFF" {
			data := w.Body.Bytes()
			if len(data) != 48 || binary.LittleEndian.Uint32(data[24:]) != 24000 || binary.LittleEndian.Uint32(data[40:]) != 4 {
				t.Fatal(data)
			}
		}
		if tc.want == "event: speech.audio.done" && strings.Count(w.Body.String(), "event: speech.audio.delta") != 2 {
			t.Fatal(w.Body)
		}
	}
}
func TestTranscriptionsHTTP(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip(err)
	}
	handler := speechAPI(asrName, speechStub{})
	for _, flag := range []string{"true", "false", "bad"} {
		var body bytes.Buffer
		form := multipart.NewWriter(&body)
		form.WriteField("model", asrName)
		form.WriteField("stream", flag)
		file, err := form.CreateFormFile("file", "speech.wav")
		if err != nil {
			t.Fatal(err)
		}
		file.Write(wav(make([]byte, 4800)))
		form.Close()
		r := httptest.NewRequest("POST", "/v1/audio/transcriptions", &body)
		r.Header.Set("Content-Type", form.FormDataContentType())
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, r)
		if flag == "bad" {
			if w.Code != 400 {
				t.Fatal(w.Code)
			}
			continue
		}
		if w.Code != 200 || !strings.Contains(w.Body.String(), `"text":"测试"`) {
			t.Fatal(w.Body)
		}
		if flag == "true" && (!strings.Contains(w.Body.String(), "event: transcript.text.delta") || !strings.Contains(w.Body.String(), "event: transcript.text.done")) {
			t.Fatal(w.Body)
		}
	}
}

func TestPCM16WAV(t *testing.T) {
	data := wav(make([]byte, 800))
	read := func(b []byte) []float32 { return pcm16WAV(bytes.NewReader(b), int64(len(b))) }
	if read(data) != nil {
		t.Fatal("24 kHz requires resampling")
	}
	put := binary.LittleEndian.PutUint32
	put(data[24:], 16000)
	put(data[28:], 32000)
	put(data[44:], 0x7fff8000)
	data = bytes.Join([][]byte{data[:36], []byte("LIST\x01\x00\x00\x00x\x00"), data[36:]}, nil)
	put(data[4:], uint32(len(data)-8))
	if x := read(data); len(x) != 400 || x[0] != -1 || x[1] != 32767.0/32768 {
		t.Fatal("incorrect padded WAV decode")
	}
	for _, off := range []int{0, 4, 8, 12, 16, 20, 22, 24, 28, 32, 34, 40, 46, 50} {
		b := bytes.Clone(data)
		b[off] = 255
		if read(b) != nil {
			t.Fatalf("accepted bad header at offset %d", off)
		}
	}
	if read(data[:len(data)-1]) != nil {
		t.Fatal("accepted truncated audio")
	}
}
