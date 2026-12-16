// Package tokenizer implements the demo's character vocabulary.
package tokenizer

import "strings"

type Vocabulary string

func (v Vocabulary) ID(r rune) (int, bool) {
	i := strings.IndexRune(string(v), r)
	return i, i >= 0
}
