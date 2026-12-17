//go:build !hip || !linux || !amd64

package main

import "errors"

func runQwen4(string, []string) error {
	return errors.New("Qwen4 requires Linux amd64 with HIP, use ./scripts/perch run qwen4-35b-a3b")
}
