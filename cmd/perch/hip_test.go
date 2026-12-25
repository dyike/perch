//go:build hip && linux && amd64

package main

import (
	"bytes"
	"errors"
	"os"
	"strings"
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
		precision              bool
		policy                 string
		device, whole, mtp     bool
		depth                  int
		mixed, greedy, invalid bool
	}{
		{true, "default", true, false, true, 0, true, true, false},
		{true, "default", true, false, false, 0, true, false, false},
		{true, "default", true, false, true, 2, true, false, false},
		{true, "greedy", true, false, true, 0, true, true, false},
		{true, "auto", true, false, true, 0, true, false, false},
		{true, "default", false, false, false, 0, false, false, false},
		{true, "default", true, true, false, 0, false, false, false},
		{false, "default", true, false, true, 0, false, false, false},
		{false, "gufo", true, false, true, 0, false, true, false},
		{true, "gufo", true, false, false, 0, false, false, true},
		{true, "gufo", true, false, true, 3, false, false, true},
		{true, "invalid", true, false, true, 0, false, false, true},
	} {
		mixed, greedy, err := inferenceOptions(tc.precision, tc.policy, tc.device, tc.whole, tc.mtp, tc.depth)
		if (err != nil) != tc.invalid || mixed != tc.mixed || greedy != tc.greedy {
			t.Errorf("%+v got mixed=%t greedy=%t err=%v", tc, mixed, greedy, err)
		}
	}
}

func TestPrefillSettings(t *testing.T) {
	for _, tc := range []struct {
		args  []string
		valid bool
	}{
		{[]string{"-config", "../../perch.example.toml"}, true},
		{[]string{"-prefill-batch=512", "-expert-slots=64"}, true},
		{[]string{"-profile=gufo", "-mtp-policy=gufo"}, true},
		{[]string{"-profile=mixed"}, true},
		{[]string{"-profile=legacy"}, true},
		{[]string{"-profile=bad"}, false},
		{[]string{"-prefill-batch=0"}, false},
		{[]string{"-prefill-batch=4097"}, false},
		{[]string{"-expert-slots=96"}, false},
	} {
		args := append([]string{modelName, "-config=none", "-print-config"}, tc.args...)
		if err := runQwen4("run", args); (err == nil) != tc.valid {
			t.Errorf("%v: %v", tc.args, err)
		}
	}
}

func TestFlashNextGufoConflicts(t *testing.T) {
	for _, arg := range []string{"-mixed-precision=false", "-half-output"} {
		err := runFlashNext("run", []string{"-gufo-prefill", arg, "-prompt", "test", "-dir", t.TempDir()})
		if err == nil || !strings.Contains(err.Error(), "-gufo-prefill") {
			t.Errorf("combining -gufo-prefill and %s returned %v", arg, err)
		}
	}
}

func TestFlashNextMTPDepth(t *testing.T) {
	for _, args := range [][]string{nil, {"-mtp-depth=7"}, {"-mtp-depth=3"}, {"-mtp-depth=0"}, {"-mtp=false"}} {
		// A missing prompt file stops the run after flag validation, before loading weights.
		err := runFlashNext("run", append([]string{"-prompt-file", t.TempDir() + "/missing"}, args...))
		if !errors.Is(err, os.ErrNotExist) {
			t.Errorf("%v returned %v", args, err)
		}
	}
	for _, args := range [][]string{{"-mtp=false", "-mtp-depth=3"}, {"-mtp=false", "-mtp-depth=0"}, {"-mtp", "-mtp-depth=-1"}, {"-mtp", "-mtp-depth=8"}} {
		err := runFlashNext("run", append([]string{"-prompt", "test", "-dir", t.TempDir()}, args...))
		if err == nil || !strings.Contains(err.Error(), "-mtp-depth") {
			t.Errorf("%v returned %v", args, err)
		}
	}
}
