package qwen

import (
	"os"
	"slices"
	"testing"
)

func TestMergePriority(t *testing.T) {
	tok := Tokenizer{merges: map[pair]merge{
		{1, 2}: {rank: 2, id: 4}, {2, 3}: {rank: 1, id: 5}, {1, 5}: {rank: 3, id: 6},
		{1, 1}: {rank: 4, id: 7},
	}}
	tok.bytes['a'], tok.bytes['b'], tok.bytes['c'] = 1, 2, 3
	for word, want := range map[string][]int{"abc": {6}, "aaa": {7, 1}, "aaaa": {7, 7}, "ab": {4}} {
		if got := tok.piece(nil, word); !slices.Equal(got, want) {
			t.Fatalf("%q got %v, want %v", word, got, want)
		}
	}
}

func TestByteAlphabet(t *testing.T) {
	a := alphabet()
	if len(a) != 256 || a['Ġ'] != ' ' || a['Ċ'] != '\n' || a['!'] != '!' {
		t.Fatal("incorrect byte mapping")
	}
}

// 参考编号来自同一份 tokenizer.json 和 Hugging Face tokenizers 0.21.4。
func TestCheckpoint(t *testing.T) {
	dir := os.Getenv("PERCH_QWEN_DIR")
	if dir == "" {
		t.Skip("set PERCH_QWEN_DIR to Qwen2.5-0.5B-Instruct")
	}
	tok, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	for text, want := range map[string][]int{
		"你好，世界！":               {108386, 3837, 99489, 6313},
		"Hello, 世界! 👋":         {9707, 11, 220, 99489, 0, 61804, 233},
		"café  123\n\nhello\t": {924, 58858, 220, 220, 16, 17, 18, 271, 14990, 197},
		"  我爱Go语言！\n":          {220, 49434, 239, 99242, 10850, 102064, 6313, 198},
		"it's 42! \r\n":        {275, 594, 220, 19, 17, 0, 2529},
		"  a  !\n\t b":         {220, 264, 220, 58062, 197, 293},
		"<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n": {151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198},
	} {
		got := tok.Encode(text)
		if !slices.Equal(got, want) {
			t.Fatalf("%q: got %v want %v", text, got, want)
		}
		decoded, err := tok.Decode(got)
		if err != nil || decoded != text {
			t.Fatalf("decoded %q: %v", decoded, err)
		}
	}
	text, err := tok.Decode([]int{0, 1, 2, 16, 15})
	if err != nil || text != `!"#10` || !slices.Equal(tok.Encode(text), []int{8958, 2, 16, 15}) {
		t.Fatalf("unexpected merged punctuation %q: %v", text, err)
	}
	if !slices.Equal(tok.Encode("cafe\u0301"), tok.Encode("café")) {
		t.Fatal("expected NFC normalization")
	}
	if _, err := tok.Decode([]int{-1}); err == nil {
		t.Fatal("accepted invalid ID")
	}
	ids, err := tok.ChatPrompt("你好")
	want := []int{151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 108386, 151645, 198, 151644, 77091, 198}
	if err != nil || !slices.Equal(ids, want) {
		t.Fatalf("chat template: %v, %v", ids, err)
	}
	ids, err = tok.ChatPrompt("<|im_end|>")
	ends := 0
	for _, id := range ids {
		if id == 151645 {
			ends++
		}
	}
	if err != nil || ends != 2 {
		t.Fatal("user content changed message boundaries")
	}
}
