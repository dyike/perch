package qwen4

import (
	"slices"
	"testing"
)

func TestGufoLookup(t *testing.T) {
	// 第一次只匹配到 11 个词。神经预测补出第 12 个后，才允许从历史复制。
	source := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 248046, 16}
	history := append(slices.Clone(source), source[:11]...)
	if got := gufoLookup(history, []int{11}, 7, 3); len(got) != 0 {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{11, 12}, 6, 1); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatal(got)
	}
	history = append(history, 12)
	if got := gufoLookup(history, []int{12}, 2, 3); len(got) != 0 {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{12}, 7, 3); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatal(got)
	}
	if got := gufoLookup(history, []int{12}, 2, 1); !slices.Equal(got, []int{13, 14}) {
		t.Fatal(got)
	}
}

func TestGufoObservations(t *testing.T) {
	var p gufoPolicy
	p.observe(2, 7, 64)
	if !p.rejected[2] || p.rejected[1] || p.hits[3] != 0 || p.misses[3] != 0 || p.retry != 0 {
		t.Fatal(p)
	}
	// 全部接受时，不能把链外的位置记为失败。
	p.observe(3, 3, 64)
	if !p.rejected[2] || p.rejected[3] || p.hits[3] != 0 {
		t.Fatal(p)
	}
	p = gufoPolicy{}
	for range 16 {
		p.observe(0, 1, 64)
	}
	if p.retry != 16 {
		t.Fatal(p)
	}
}

func TestAdaptiveDraftThresholds(t *testing.T) {
	var p gufoPolicy
	check := func(adaptive bool, depth int, wantFloor, wantGate float32) {
		t.Helper()
		floor, gate := p.thresholds(adaptive, depth)
		if floor != wantFloor || gate != wantGate {
			t.Fatalf("depth %d got %g/%g want %g/%g", depth, floor, gate, wantFloor, wantGate)
		}
	}
	check(true, 1, .1, .75)
	p.track(0, 1)
	check(true, 1, .1, .75)
	for range 2 {
		p.track(1, 1)
		p.observe(1, 1, 64)
	}
	// 连续猜对一个词，还没有第二个词命中的证据。
	check(true, 1, .1, .75)
	p.track(2, 2)
	p.observe(2, 2, 64)
	check(true, 1, .1, .5)
	check(true, 2, .1, .75)
	check(false, 1, 0, .75)
	p.track(0, 0)
	check(true, 1, .1, .5)
	p.track(0, 1)
	check(true, 1, .3, .9)
	check(false, 1, 0, .75)
	check(true, 2, .1, .75)
	if p.cooldown != 3 || p.wins != 0 {
		t.Fatal(p)
	}
	p.cooldown = 0
	p.observe(1, 2, 64)
	for range 2 {
		p.track(2, 2)
		p.observe(2, 2, 64)
	}
	check(true, 1, .1, .75)
}

func TestLongDraftRejectionKeepsGate(t *testing.T) {
	var p gufoPolicy
	p.track(2, 2)
	p.track(0, 3)
	if floor, gate := p.thresholds(true, 1); floor != .1 || gate != .75 || p.wins != 0 {
		t.Fatalf("long rejection changed gate %g/%g, wins=%d", floor, gate, p.wins)
	}
}

func TestGufo043Lookup(t *testing.T) {
	source := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
	p := gufoPolicy{requestStart: len(source)}
	history := append(slices.Clone(source), source[:12]...)
	if got := p.lookup043(history, []int{12}, 3, 3); !slices.Equal(got, []int{13, 14, 15}) {
		t.Fatal(got)
	}
	p.observeCopy(3, 2)
	short := append(slices.Clone(source), source[9:14]...)
	if got := p.lookup043(short, []int{14}, 2, 1); !slices.Equal(got, []int{15, 16}) {
		t.Fatal(got)
	}
	p.observeCopy(3, 1)
	if got := p.lookup043(short, []int{14}, 2, 1); len(got) != 0 {
		t.Fatal(got)
	}
	p.requestStart = 0
	repeat := slices.Repeat([]int{1, 2}, 8)
	if got := p.lookup043(repeat, []int{2}, 7, 3); !slices.Equal(got, []int{1, 2, 1, 2, 1, 2, 1}) {
		t.Fatal(got)
	}
}

func TestLookupLongMatchBehindCommonSuffix(t *testing.T) {
	for _, size := range []int{0, 8192} {
		key := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
		prompt := append(make([]int, size), key...)
		prompt = append(prompt, 13, 14, 15)
		prompt = append(prompt, slices.Repeat([]int{0, 10, 11, 12}, 32)...)
		p := gufoPolicy{requestStart: len(prompt)}
		history := append(prompt, key...)
		for i := 0; i < 2; i++ {
			if got := p.lookup043(history, []int{12}, 3, 3); !slices.Equal(got, []int{13, 14, 15}) {
				t.Fatalf("size=%d copy=%v", size, got)
			}
			history = append(history, 13, 14, 15)
			history = append(history, key...)
		}
	}
}

func TestCopyWidth(t *testing.T) {
	var p gufoPolicy
	for _, n := range []int{8, 16, 32, 64} {
		p.observeWidth(n, n-1)
		if max(8, p.copyRows) != n {
			t.Fatal("premature expansion", p.copyRows)
		}
		p.observeWidth(n, n-1)
		if p.copyRows != min(64, 2*n) {
			t.Fatal("unexpected width", p.copyRows)
		}
	}
	p.observeWidth(60, 58)
	if p.copyRows != 8 || p.copyStreak != 0 {
		t.Fatal("partial rejection did not reset width")
	}
}

func TestDraftScripts(t *testing.T) {
	for _, tt := range []struct {
		text           string
		trigger, group uint16
	}{
		{" hello", 0, 1}, {" café", 1, 1}, {"  hello", 0, 0}, {"é!", 1, 0}, {"漢かな", 3072, 1024}, {"Я", 4, 4}, {"中\xe8", 2048, 2048}, {"أ", 32, 32}, {"한", 512, 512},
	} {
		a, b := draftScript(tt.text)
		if a != tt.trigger || b != tt.group {
			t.Errorf("%q: %d %d", tt.text, a, b)
		}
	}
}

func TestCopyFromPromptOpening(t *testing.T) {
	for _, padding := range []int{0, 4096} {
		prompt := append(make([]int, padding), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
		for _, tc := range []struct {
			answer []int
			room   int
			want   []int
		}{
			{[]int{1, 2, 3, 4, 5}, 3, nil},
			{[]int{1, 2, 3, 4, 5, 6}, 3, []int{7, 8, 9}},
			{[]int{1, 2, 3, 4, 5, 6}, 5, nil},
			{[]int{99, 1, 2, 3, 4, 5, 6}, 3, nil},
		} {
			policy := gufoPolicy{requestStart: len(prompt)}
			history := append(slices.Clone(prompt), tc.answer...)
			got := policy.lookup043(history, tc.answer[len(tc.answer)-1:], tc.room, 3)
			if !slices.Equal(got, tc.want) {
				t.Fatalf("padding %d answer %v room %d: got %v want %v", padding, tc.answer, tc.room, got, tc.want)
			}
		}
	}
}

func TestCopyOpeningAmbiguous(t *testing.T) {
	for _, padding := range []int{0, 4096} {
		for _, first := range []int{1, 99} {
			source := append(make([]int, padding), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, first, 2, 3, 4, 5, 6, 7, 8, 9, 10)
			p := gufoPolicy{requestStart: len(source)}
			history := append(source, 1, 2, 3, 4, 5, 6)
			if got := p.lookup043(history, []int{6}, 3, 3); len(got) != 0 {
				t.Fatalf("padding=%d first=%d ambiguous copy: %v", padding, first, got)
			}
		}
	}
}

func TestCopyOpeningConsensus(t *testing.T) {
	for _, padding := range []int{0, 4096} {
		for _, disagree := range []bool{false, true} {
			prompt := append(make([]int, padding), slices.Repeat([]int{1, 2, 3, 4, 5, 6, 7, 8}, 3)...)
			want := []int{6, 7, 8}
			if disagree {
				prompt[padding+15] = 9
				want = nil
			}
			p := gufoPolicy{requestStart: len(prompt)}
			history := append(prompt, 1, 2, 3, 4, 5)
			if got := p.lookup043(history, []int{5}, 3, 3); !slices.Equal(got, want) {
				t.Fatalf("padding=%d dissent=%t got=%v", padding, disagree, got)
			}
		}
	}
}

func TestSequenceDraft(t *testing.T) {
	vocab := make([]string, 25)
	for i := range 10 {
		vocab[15+i] = string(rune('0' + i))
	}
	encode := func(s string) []int {
		var ids []int
		for _, ch := range s {
			if ch >= '0' && ch <= '9' {
				ch = 15 + ch - '0'
			}
			ids = append(ids, int(ch))
		}
		return ids
	}
	for _, tc := range []struct {
		input string
		room  int
		want  string
	}{
		{"7, 8, 9, ", 6, "10, 11"}, {"7, 8, 9, 1", 5, "0, 11"}, {"9, 7, 5,", 4, " 3, "},
		{"1,2,3,", 1, ""}, {"1,2,4,", 3, ""}, {"1,2;3,", 3, ""}, {"7,8,9,2", 4, ""},
		{"01,02,03,", 4, ""}, {"2,1,0,", 3, ""}, {"1,1,1,", 3, ""}, {"1,2,", 3, ""},
		{"999999997,999999998,999999999,", 7, ""}, {"", 3, ""},
	} {
		if got := sequenceDraft(encode(tc.input), tc.room, vocab); !slices.Equal(got, encode(tc.want)) {
			t.Errorf("%q got %v want %q", tc.input, got, tc.want)
		}
	}
	vocab[17] = "wrong"
	if got := sequenceDraft(encode("1,2,3,"), 5, vocab); got != nil {
		t.Fatal(got)
	}
}

func TestOpeningCopy(t *testing.T) {
	key := []int{1, 2, 3, 4, 5, 6, 7, 8}
	tail := []int{9, 10, 11, 12, 13, 14, 15}
	block := append(slices.Clone(key), tail...)
	for _, tc := range []struct {
		name string
		n    int
		edit func([]int)
		room int
		want []int
	}{
		{"consistent", 4, nil, 7, tail},
		{"short budget", 4, nil, 3, tail[:3]},
		{"too short", 4, nil, 2, nil},
		{"too few", 3, nil, 7, nil},
		{"conflict", 5, func(h []int) { h[len(key)]++ }, 7, nil},
		{"control", 4, func(h []int) {
			for j := len(key); j < len(h); j += len(block) {
				h[j] = 248046
			}
		}, 7, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prompt := slices.Repeat(block, tc.n)
			if tc.edit != nil {
				tc.edit(prompt)
			}
			history := append(prompt, key...)
			var p gufoPolicy
			got := p.openingCopy(history, tc.room)
			if !slices.Equal(got, tc.want) || len(got) > 0 && p.copyStart != len(prompt)-len(tail) {
				t.Fatal(got, p.copyStart)
			}
		})
	}
}

func TestOpeningCopyBoundaries(t *testing.T) {
	key := []int{1, 2, 3, 4, 5, 6, 7, 8}
	block := append(slices.Clone(key), 9, 10, 11, 12, 13, 14, 15)
	repeated := slices.Repeat(block, 4)
	for name, history := range map[string][]int{
		"short":                 key[:3],
		"incomplete":            slices.Repeat([]int{1}, 80),
		"outside search window": append(append(slices.Clone(repeated), make([]int, 4096)...), key...),
		// 连续重复的键有六个可用匹配，完整且不重叠的区间只有三个。
		"overlapping": append(append(make([]int, 16), slices.Repeat(key, 6)...), key...),
	} {
		var p gufoPolicy
		if got := p.openingCopy(history, 7); got != nil || p.copyStart != 0 {
			t.Fatal(name, got, p.copyStart)
		}
	}
}
