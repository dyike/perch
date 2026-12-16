//go:build hip && linux && amd64

package main

import (
	"bytes"
	"testing"
)

func TestHIPGeneration(t *testing.T) {
	for _, tc := range []struct {
		model, prompt string
		cache         bool
	}{
		{"tiny", "a", true}, {"attention", "ac", true}, {"attention", "bc", false},
	} {
		var out, trace [2]bytes.Buffer
		for i, name := range []string{"cpu", "hip"} {
			if err := generate(&out[i], &trace[i], "../../examples/"+tc.model+"/model.json", tc.prompt, 5, tc.cache, name); err != nil {
				t.Fatal(err)
			}
		}
		if out[0].String() != out[1].String() || trace[0].String() != trace[1].String() {
			t.Errorf("%+v: CPU %q %q, HIP %q %q", tc, out[0].String(), trace[0].String(), out[1].String(), trace[1].String())
		}
	}
}
