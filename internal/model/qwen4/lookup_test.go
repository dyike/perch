package qwen4

import (
	"slices"
	"testing"
)

func TestLookupDraft(t *testing.T) {
	for _, tc := range []struct {
		history []int
		limit   int
		want    []int
	}{
		{[]int{1, 2, 3, 4, 1, 2, 3}, 3, nil},
		{[]int{1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4}, 2, []int{5, 6}},
		{[]int{1, 2, 1, 2, 1, 2}, 3, []int{1, 2, 1}},
		{[]int{1, 2, 3, 4, 5, 248046, 6, 1, 2, 3, 4}, 3, []int{5}},
		{[]int{1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 7, 1, 2, 3, 4, 5}, 1, []int{6}},
		{[]int{1, 2, 3, 4, 5, 1, 2, 3, 4, 7, 1, 2, 3, 4}, 1, []int{7}},
	} {
		if got, _ := lookupDraft(tc.history, tc.limit); !slices.Equal(got, tc.want) {
			t.Errorf("%v: got %v want %v", tc.history, got, tc.want)
		}
	}
}

func TestLookupDraftMatchLength(t *testing.T) {
	for _, n := range []int{4, 7, 8, 32, 33} {
		history := make([]int, n+1)
		got, matched := lookupDraft(history, 3)
		if matched != min(n, 32) || len(got) != 3 {
			t.Fatalf("suffix=%d matched=%d candidates=%v", n, matched, got)
		}
	}
}
