// Package weights reads the tiny ASCII models used for development.
package weights

import (
	"encoding/json"
	"fmt"
	"os"
	"strings"

	"github.com/dyike/perch/internal/tokenizer"
)

// Transformer holds a single two-dimensional attention head and feed-forward block.
type Transformer struct {
	Embedding []float32 `json:"embedding"`
	Query     []float32 `json:"query"`
	Key       []float32 `json:"key"`
	Value     []float32 `json:"value"`
	Up        []float32 `json:"up"`
	Down      []float32 `json:"down"`
	Output    []float32 `json:"output"`
}

const Width = 2

type File struct {
	Transformer *Transformer         `json:"transformer,omitempty"`
	Vocabulary  tokenizer.Vocabulary `json:"vocabulary"`
	Matrix      []float32            `json:"matrix"`
}

func Load(path string) (*File, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var f File
	if err := json.Unmarshal(data, &f); err != nil {
		return nil, err
	}
	n := len(f.Vocabulary)
	if n == 0 || n > 128 {
		return nil, fmt.Errorf("expected a nonempty ASCII vocabulary")
	}
	for i, r := range f.Vocabulary {
		if r > 127 || strings.IndexByte(string(f.Vocabulary), byte(r)) != i {
			return nil, fmt.Errorf("vocabulary must contain distinct ASCII characters")
		}
	}
	if t := f.Transformer; t != nil {
		if f.Matrix != nil || len(t.Embedding) != n*Width || len(t.Output) != n*Width {
			return nil, fmt.Errorf("expected transformer embedding and output with %d values each and no bigram matrix", n*Width)
		}
		for _, w := range [][]float32{t.Query, t.Key, t.Value, t.Up, t.Down} {
			if len(w) != Width*Width {
				return nil, fmt.Errorf("expected square transformer projection of width %d", Width)
			}
		}
	} else if len(f.Matrix) != n*n {
		return nil, fmt.Errorf("expected square bigram matrix")
	}
	return &f, nil
}
