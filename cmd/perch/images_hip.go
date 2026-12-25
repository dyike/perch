//go:build hip && linux && amd64

package main

import (
	"image"
	"path/filepath"

	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

func withVision(m imageEngine, path, dir string, dim int) generator {
	if path == "" {
		path = filepath.Join(filepath.Dir(filepath.Clean(dir)), "mmproj-BF16.gguf")
	}
	return &visionModel{m, func(images []image.Image) ([]qwen4.VisionImage, error) {
		mul, close, err := hip.VisionGEMM()
		if err != nil {
			return nil, err
		}
		defer close()
		return qwen4.EncodeImages(path, dim, images, mul)
	}}
}
