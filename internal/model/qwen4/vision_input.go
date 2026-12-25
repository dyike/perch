package qwen4

import (
	"errors"

	"github.com/dyike/perch/internal/compute"
)

const ImageMarker = "\x00image\x00"

// ExpandImages replaces a single image placeholder per attachment with
// the exact number of projected rows, before context accounting.
func ExpandImages(ids []int, images []VisionImage) ([]int, error) {
	var result []int
	for _, id := range ids {
		if id != imagePad {
			result = append(result, id)
			continue
		}
		if len(images) == 0 {
			return nil, errors.New("missing image")
		}
		result = append(result, 248053)
		for range images[0].Cols * images[0].Rows {
			result = append(result, imagePad)
		}
		result = append(result, 248054)
		images = images[1:]
	}
	if len(images) > 0 {
		return nil, errors.New("unused image")
	}
	return result, nil
}

type visionInput struct {
	embeddings map[int][]float32
	angles     []float32
}

// Interleaved multimodal RoPE: the image shares a time coordinate,
// while the other two axes progress by grid row and column.
func visualInput(prompt []int, images []VisionImage, dim, end int) (*visionInput, error) {
	if end < len(prompt) || dim <= 0 {
		return nil, errors.New("invalid visual input dimensions")
	}
	base := ropeTable(end)
	v := &visionInput{embeddings: map[int][]float32{}, angles: make([]float32, end*64)}
	for i, pos := 0, 0; i < end; {
		if i >= len(prompt) || prompt[i] != imagePad {
			copy(v.angles[i*64:][:64], base[pos*64:][:64])
			i++
			pos++
			continue
		}
		if len(images) == 0 {
			return nil, errors.New("missing visual features")
		}
		img := images[0]
		images = images[1:]
		count := img.Rows * img.Cols
		if img.Rows <= 0 || img.Cols <= 0 || count > len(prompt)-i || len(img.Data) != dim*count {
			return nil, errors.New("invalid image grid")
		}
		for j := range count {
			if prompt[i] != imagePad {
				return nil, errors.New("invalid image placeholder")
			}
			v.embeddings[i] = img.Data[j*dim:][:dim]
			for pair := range 32 {
				p := pos
				switch pair % 3 {
				case 1:
					p += j / img.Cols
				case 2:
					if pair < 30 {
						p += j % img.Cols
					}
				}
				for _, k := range [2]int{pair, pair + 32} {
					v.angles[i*64+k] = base[p*64+k]
				}
			}
			i++
		}
		pos += max(img.Rows, img.Cols)
	}
	if len(images) != 0 {
		return nil, errors.New("unused visual features")
	}
	return v, nil
}

func useVisualIndex(gpu Accelerator, angles []float32) func() {
	if index, ok := gpu.(interface{ SetIndexAngles([]float32) }); ok {
		index.SetIndexAngles(angles)
		return func() { index.SetIndexAngles(nil) }
	}
	return func() {}
}

func (m *Model) GenerateImages(prompt []int, n int, imgs []VisionImage, emit func(string) error) (Result, error) {
	if !m.DeviceDecode || m.decoder != nil || m.flash != nil {
		return Result{}, errors.New("images require standard single-session device decode")
	}
	end := len(prompt) + n
	if end > MaxContext {
		return Result{}, errors.New("image context too large")
	}
	v, err := visualInput(prompt, imgs, width, max(compute.QwenDenseContext, end))
	if err != nil {
		return Result{}, err
	}
	defer useVisualIndex(m.gpu, v.angles)()
	// Prefix keys contain token IDs only, so different pictures collide.
	m.ClearPrefix()
	reuse, path := m.ReusePrefix, m.ssdPath
	m.ReusePrefix, m.ssdPath, m.vision = false, "", v
	defer func() { m.ClearPrefix(); m.ReusePrefix, m.ssdPath, m.vision = reuse, path, nil }()
	return m.Generate(prompt, n, emit)
}

func (s *FlashNextSession) GenerateImages(prompt []int, n int, imgs []VisionImage, emit func(string) error) (r Result, err error) {
	gpu, ok := s.engine.(interface{ SetVisionAngles([]float32) error })
	if !ok {
		return r, errors.New("images require Flash-Next GPU engine")
	}
	end := max(compute.QwenDenseContext, (s.capacity+3)&^3)
	v, err := visualInput(prompt, imgs, flashWidth, end)
	if err != nil {
		return r, err
	}
	if err = gpu.SetVisionAngles(v.angles); err != nil {
		return r, err
	}
	defer useVisualIndex(s.gpu, v.angles)()
	s.seq.vision = v
	defer func() {
		s.seq.vision = nil
		err = errors.Join(err, gpu.SetVisionAngles(ropeTable(end)[:end*64]))
	}()
	return s.Generate(prompt, n, emit)
}

// Draft rows pair hidden state i with the embedding at i+1.
// Copy before normalization so the target sees unmodified visual features.
func (s *session) draftEmbedding(pos int, dst []float32) {
	if s.vision != nil {
		if row := s.vision.embeddings[pos+1]; row != nil {
			copy(dst, row)
		}
	}
}
