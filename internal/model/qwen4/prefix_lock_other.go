//go:build !linux && !darwin

package qwen4

import (
	"errors"
	"os"
)

func lockPrefixDir(string) (*os.File, error) {
	return nil, errors.New("SSD prefix directory locking unavailable")
}
