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

func TestInferenceOptions(t *testing.T) {
	for _, tc := range []struct {
		profile, policy      string
		device, whole, mtp   bool
		depth                int
		mixed, gufo, invalid bool
	}{
		{"gufo", "default", true, false, true, 0, true, true, false},
		{"gufo", "default", true, false, false, 0, true, false, false},
		{"mixed", "default", true, false, true, 0, true, true, false},
		{"mixed", "default", true, false, false, 0, true, false, false},
		{"mixed", "default", true, false, true, 2, true, false, false},
		{"mixed", "auto", true, false, true, 0, true, false, false},
		{"mixed", "default", false, false, false, 0, false, false, false},
		{"mixed", "default", true, true, false, 0, false, false, false},
		{"legacy", "default", true, false, true, 0, false, false, false},
		{"legacy", "gufo", true, false, true, 0, false, true, false},
		{"mixed", "gufo", true, false, false, 0, false, false, true},
		{"mixed", "gufo", true, false, true, 3, false, false, true},
		{"invalid", "default", true, false, true, 0, false, false, true},
		{"mixed", "invalid", true, false, true, 0, false, false, true},
	} {
		mixed, gufo, err := inferenceOptions(tc.profile, tc.policy, tc.device, tc.whole, tc.mtp, tc.depth)
		if (err != nil) != tc.invalid || mixed != tc.mixed || gufo != tc.gufo {
			t.Errorf("%+v got mixed=%t gufo=%t err=%v", tc, mixed, gufo, err)
		}
	}
}
