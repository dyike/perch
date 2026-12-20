//go:build linux || darwin

package qwen4

import (
	"os"

	"golang.org/x/sys/unix"
)

// Closing the directory descriptor releases the lock, including after a crash.
func lockPrefixDir(dir string) (*os.File, error) {
	f, err := os.Open(dir)
	if err != nil {
		return nil, err
	}
	if err = unix.Flock(int(f.Fd()), unix.LOCK_EX); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}
