package qwen4

import (
	"slices"
	"testing"
)

func TestImageGridAndPositions(t *testing.T) {
	images := []VisionImage{{Rows: 2, Cols: 3, Data: []float32{1, 2, 3, 4, 5, 6}}, {Rows: 1, Cols: 1, Data: []float32{7}}}
	ids, err := ExpandImages([]int{5, imagePad, 6, imagePad, 7}, images)
	if err != nil || !slices.Equal(ids, []int{5, 248053, imagePad, imagePad, imagePad, imagePad, imagePad, imagePad, 248054, 6, 248053, imagePad, 248054, 7}) {
		t.Fatal(ids, err)
	}
	v, err := visualInput(ids, images, 1, 24)
	if err != nil {
		t.Fatal(err)
	}
	if v.embeddings[6][0] != 5 || v.embeddings[11][0] != 7 {
		t.Fatal(v.embeddings)
	}
	base := ropeTable(24)
	for _, p := range []struct{ row, pair, pos int }{{1, 0, 1}, {7, 0, 2}, {7, 1, 3}, {7, 2, 4}, {8, 0, 5}, {11, 0, 8}, {15, 3, 12}} {
		if v.angles[p.row*64+p.pair] != base[p.pos*64+p.pair] {
			t.Fatal(p)
		}
	}
	if _, err = ExpandImages(ids, nil); err == nil {
		t.Fatal("missing images")
	}
	if _, err = visualInput(ids, images, 2, 24); err == nil {
		t.Fatal("wrong projection width")
	}
}

func TestVisionPatchOrder(t *testing.T) {
	for i, want := range [][2]int{{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0}, {3, 0}, {2, 1}, {3, 1}, {0, 2}} {
		x, y := patchXY(i, 2)
		if [2]int{x, y} != want {
			t.Fatal(i, x, y)
		}
	}
	if _, err := projectWeights([]byte("GGUF"), width); err == nil {
		t.Fatal("accepted invalid GGUF")
	}
}

func TestDraftVisualShift(t *testing.T) {
	m := &Model{vision: &visionInput{embeddings: map[int][]float32{2: {3, 4}}}}
	s := session{Model: m}
	dst := []float32{1, 2}
	s.draftEmbedding(0, dst)
	if dst[0] != 1 {
		t.Fatal("changed text")
	}
	s.draftEmbedding(1, dst)
	if !slices.Equal(dst, []float32{3, 4}) {
		t.Fatal(dst)
	}
	dst[0] = 0
	if m.vision.embeddings[2][0] != 3 {
		t.Fatal("draft changed target features")
	}
}
