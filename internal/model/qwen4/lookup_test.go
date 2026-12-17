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
		if got := lookupDraft(tc.history, tc.limit); !slices.Equal(got, tc.want) {
			t.Errorf("%v: got %v want %v", tc.history, got, tc.want)
		}
	}
}
