package main

import (
	"bytes"
	"encoding/base64"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"strings"

	"github.com/dyike/perch/internal/model/qwen4"
)

type imageEngine interface {
	generator
	GenerateImages([]int, int, []qwen4.VisionImage, func(string) error) (qwen4.Result, error)
}

type visionModel struct {
	imageEngine
	encode func([]image.Image) ([]qwen4.VisionImage, error)
}

func (m *visionModel) ClearPrefix() {
	if c, ok := m.imageEngine.(interface{ ClearPrefix() }); ok {
		c.ClearPrefix()
	}
}

const maxImages = 4

func decodeImage(data []byte) (image.Image, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width < 1 || cfg.Height < 1 || int64(cfg.Width)*int64(cfg.Height) > 12_000_000 {
		return nil, errors.New("expected PNG or JPEG up to 12 megapixels")
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	return img, err
}

func dataImage(url string) (image.Image, error) {
	header, encoded, ok := strings.Cut(url, ",")
	if !ok || header != "data:image/jpeg;base64" && header != "data:image/png;base64" {
		return nil, errors.New("image must be an inline base64 PNG or JPEG data URL")
	}
	b, err := base64.StdEncoding.DecodeString(encoded)
	if err != nil {
		return nil, err
	}
	return decodeImage(b)
}

func localImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, maxChatBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxChatBytes {
		return nil, errors.New("image file too large")
	}
	return decodeImage(data)
}

// Per-request wrapper. It never shares visual rows between HTTP requests.
type imageTurn struct {
	*visionModel
	images []qwen4.VisionImage
}

func (t *imageTurn) ChatIDs(msg []qwen4.Message) ([]int, error) {
	ids, err := t.imageEngine.ChatIDs(msg)
	if err != nil {
		return nil, err
	}
	return qwen4.ExpandImages(ids, t.images)
}

func (t *imageTurn) Generate(ids []int, n int, emit func(string) error) (qwen4.Result, error) {
	return t.GenerateImages(ids, n, t.images, emit)
}

func attachImages(m generator, imgs []image.Image) (generator, error) {
	if len(imgs) == 0 {
		return m, nil
	}
	v, ok := m.(*visionModel)
	if !ok {
		return nil, errors.New("images require single-session inference and a matching -mmproj")
	}
	if len(imgs) > maxImages {
		return nil, errors.New("at most four images per conversation")
	}
	images, err := v.encode(imgs)
	if err != nil {
		return nil, err
	}
	return &imageTurn{v, images}, nil
}
