package qwen4

import (
	"slices"
	"strconv"
)

// sequenceDraft recognizes repeated, numbered fields in the generated suffix.
// It only supplies candidates. The ordinary greedy verifier decides every token.
func sequenceDraft(ids []int, room int, vocab []string) []int {
	if room < 2 || len(ids) < 5 {
		return nil
	}
	// This fast path requires individual, contiguous digit tokens.
	const zero = 15
	if len(vocab) < zero+10 {
		return nil
	}
	for d := range 10 {
		if vocab[zero+d] != string(rune('0'+d)) {
			return nil
		}
	}
	digit := func(id int) bool { return id >= zero && id < zero+10 }
	// Start at the most recent complete field. A partially generated next
	// number or separator is checked against the prediction before use.
	end := len(ids)
	for end > 0 && digit(ids[end-1]) {
		end--
		if len(ids)-end > 9 {
			return nil
		}
	}
	partial := ids[end:]
	read := func() (int, []int, bool) {
		stop := end
		for end > 0 && !digit(ids[end-1]) {
			end--
			if stop-end > 8 {
				return 0, nil, false
			}
		}
		sep := ids[end:stop]
		last := end
		for end > 0 && digit(ids[end-1]) {
			end--
			if last-end > 9 {
				return 0, nil, false
			}
		}
		if last == end || last-end > 1 && ids[end] == zero {
			return 0, nil, false
		}
		v := 0
		for _, id := range ids[end:last] {
			v = v*10 + id - zero
		}
		return v, sep, true
	}
	c, tail, ok := read()
	if !ok {
		return nil
	}
	b, sep, ok := read()
	if !ok || len(sep) == 0 || len(tail) > len(sep) || !slices.Equal(tail, sep[:len(tail)]) || len(partial) > 0 && len(tail) != len(sep) {
		return nil
	}
	a, prev, ok := read()
	if !ok || !slices.Equal(sep, prev) || c-b != b-a || c == b {
		return nil
	}

	out := make([]int, 0, room+len(partial)+20)
	out = append(out, sep[len(tail):]...)
	for v := c + (c - b); len(out) < room+len(partial); v += c - b {
		if v < 0 || v > 999999999 {
			return nil
		}
		var buf [10]byte
		for _, d := range strconv.AppendInt(buf[:0], int64(v), 10) {
			out = append(out, zero+int(d-'0'))
		}
		out = append(out, sep...)
	}
	if !slices.Equal(partial, out[:len(partial)]) {
		return nil
	}
	return out[len(partial) : len(partial)+room]
}
