package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strconv"
	"time"

	"github.com/dyike/perch/internal/speech"
)

type speechEngine interface {
	Transcribe(context.Context, []float32, string, string, func(string) error) (speech.Transcript, error)
	Synthesize(context.Context, speech.Speech, func([]byte) error) error
}

type speechStream struct {
	http.ResponseWriter
	started bool
	sse     bool
}

func (s *speechStream) chunk(typ string, data []byte) error {
	s.Header().Set("Content-Type", typ)
	s.Header().Set("Cache-Control", "no-cache")
	s.Header().Set("X-Accel-Buffering", "no")
	s.started = true
	ctrl := http.NewResponseController(s.ResponseWriter)
	_ = ctrl.SetWriteDeadline(time.Now().Add(time.Minute))
	if _, err := s.Write(data); err != nil {
		return err
	}
	return ctrl.Flush()
}

func (s *speechStream) event(name string, fields object) error {
	s.sse = true
	fields["type"] = name
	data, err := json.Marshal(fields)
	if err != nil {
		return err
	}
	return s.chunk("text/event-stream", []byte(fmt.Sprintf("event: %s\ndata: %s\n\n", name, data)))
}

func speechAPI(name string, engine speechEngine) http.Handler {
	mux := http.NewServeMux()
	path := "/v1/audio/transcriptions"
	if name == ttsName {
		path = "/v1/audio/speech"
	}
	slot := make(chan struct{}, 1)
	mux.HandleFunc("POST "+path, func(w http.ResponseWriter, r *http.Request) {
		select {
		case slot <- struct{}{}:
			defer func() { <-slot }()
		default:
			http.Error(w, "speech engine busy", 429)
			return
		}
		r.Body = http.MaxBytesReader(w, r.Body, maxChatBytes)
		stream := speechStream{ResponseWriter: w}
		defer http.NewResponseController(w).SetWriteDeadline(time.Time{})
		var err error
		if name == ttsName {
			err = stream.synthesize(r, engine)
		} else {
			err = stream.transcribe(r, engine)
		}
		if err == nil || r.Context().Err() != nil {
			return
		}
		if stream.started {
			if stream.sse {
				_ = stream.event("error", object{"message": err.Error()})
			} else {
				panic(http.ErrAbortHandler)
			}
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		json.NewEncoder(w).Encode(object{"error": object{"type": "invalid_request_error", "message": err.Error()}})
	})
	return mux
}

func (s *speechStream) transcribe(r *http.Request, engine speechEngine) error {
	if err := r.ParseMultipartForm(2 << 20); err != nil {
		return errors.New("expected multipart audio upload up to 32 MiB")
	}
	defer r.MultipartForm.RemoveAll()
	get := r.PostForm.Get
	if model := get("model"); model != asrName && model != "qwen3-asr-1.7b" {
		return errors.New("expected qwen3-asr model")
	}
	format := get("response_format")
	if format != "" && format != "json" && format != "text" && format != "verbose_json" {
		return errors.New("expected json, verbose_json or text")
	}
	stream := false
	if flag := get("stream"); flag != "" {
		var err error
		stream, err = strconv.ParseBool(flag)
		if err != nil {
			return err
		}
	}
	samples, err := decodeUpload(r)
	if err != nil {
		return err
	}
	var emit func(string) error
	if stream {
		emit = func(text string) error { return s.event("transcript.text.delta", object{"delta": text}) }
	}
	result, err := engine.Transcribe(r.Context(), samples, get("language"), get("prompt"), emit)
	if err != nil {
		return err
	}
	if stream {
		return s.event("transcript.text.done", object{"text": result.Text, "language": result.Language})
	}
	if format == "text" {
		s.Header().Set("Content-Type", "text/plain; charset=utf-8")
		_, err = io.WriteString(s, result.Text)
		return err
	}
	response := object{"text": result.Text}
	if format == "verbose_json" {
		response["language"] = result.Language
		response["duration"] = float64(len(samples)) / 16000
		response["task"] = "transcribe"
	}
	s.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(s).Encode(response)
}

func (s *speechStream) synthesize(r *http.Request, engine speechEngine) error {
	var req struct {
		speech.Speech
		Model        string   `json:"model"`
		Format       string   `json:"response_format"`
		StreamFormat string   `json:"stream_format"`
		Speed        *float64 `json:"speed"`
	}
	dec := json.NewDecoder(io.LimitReader(r.Body, 1<<20))
	if dec.Decode(&req) != nil || dec.Decode(new(any)) != io.EOF {
		return errors.New("invalid speech request")
	}
	if req.Model != ttsName && req.Model != "qwen3-tts-12hz-1.7b-customvoice" {
		return errors.New("expected qwen3-tts model")
	}
	if req.Speed != nil && *req.Speed != 1 {
		return errors.New("only speed=1 supported")
	}
	if req.StreamFormat != "" && req.StreamFormat != "audio" && req.StreamFormat != "sse" {
		return errors.New("expected audio or sse")
	}
	if req.Format == "" {
		req.Format = "mp3"
		if req.StreamFormat == "sse" {
			req.Format = "pcm"
		}
	}
	if req.StreamFormat == "sse" && req.Format != "pcm" {
		return errors.New("SSE requires pcm")
	}
	mime := map[string]string{"wav": "audio/wav", "pcm": "audio/pcm", "mp3": "audio/mpeg"}[req.Format]
	if mime == "" {
		return errors.New("expected pcm, wav or mp3")
	}
	var buf bytes.Buffer
	err := engine.Synthesize(r.Context(), req.Speech, func(p []byte) error {
		if req.StreamFormat == "sse" {
			return s.event("speech.audio.delta", object{"audio": p})
		}
		if req.Format == "pcm" {
			return s.chunk(mime, p)
		}
		_, err := buf.Write(p)
		return err
	})
	if err != nil {
		return err
	}
	if req.StreamFormat == "sse" {
		return s.event("speech.audio.done", object{})
	}
	if req.Format == "pcm" {
		return nil
	}
	data, err := encodeSpeech(r.Context(), buf.Bytes(), req.Format)
	if err != nil {
		return err
	}
	s.Header().Set("Content-Type", mime)
	_, err = s.Write(data)
	return err
}

func decodeUpload(r *http.Request) ([]float32, error) {
	file, info, err := r.FormFile("file")
	if err != nil {
		return nil, errors.New("missing file")
	}
	defer file.Close()
	if samples := pcm16WAV(file, info.Size); samples != nil {
		return samples, nil
	}
	f, err := os.CreateTemp("", "perch-asr-*")
	if err != nil {
		return nil, err
	}
	defer os.Remove(f.Name())
	_, err = io.Copy(f, file)
	closeErr := f.Close()
	if err != nil {
		return nil, err
	}
	if closeErr != nil {
		return nil, closeErr
	}
	return decodeWithFFmpeg(r.Context(), f.Name())
}
