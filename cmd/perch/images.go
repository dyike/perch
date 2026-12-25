package main

import (
	"bytes"
	"errors"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"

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

const maxImages = 8

func decodeImage(data []byte) (image.Image, error) {
	cfg, _, err := image.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width < 1 || cfg.Height < 1 || int64(cfg.Width)*int64(cfg.Height) > 12_000_000 {
		return nil, errors.New("expected PNG or JPEG up to 12 megapixels")
	}
	img, _, err := image.Decode(bytes.NewReader(data))
	return img, err
}

func (r *textRequest) addImage(data []byte) (string, error) {
	if len(r.images) >= maxImages {
		return "", errors.New("too many images")
	}
	img, err := decodeImage(data)
	if err != nil {
		if bytes.HasPrefix(data, []byte("\x89PNG")) || bytes.HasPrefix(data, []byte{255, 216}) {
			return "", err
		}
		return r.media("image", data)
	}
	r.images = append(r.images, img)
	return qwen4.ImageMarker, nil
}

func localMedia(path string) ([]byte, error) {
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
		return nil, errors.New("media file too large")
	}
	return data, nil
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
		return nil, errors.New("too many images")
	}
	images, err := v.encode(imgs)
	if err != nil {
		return nil, err
	}
	return &imageTurn{v, images}, nil
}
