package main

import "testing"

func TestSSDSize(t *testing.T) {
	for s, want := range map[string]int64{"100GB": 100000000000, "100GiB": 100 << 30, "512mib": 512 << 20, "64 MB": 64000000, "123": 123} {
		if n, err := parseSSDSize(s); err != nil || n != want {
			t.Fatal(s, n, err)
		}
	}
	for _, s := range []string{"", "0", "-1GB", "1PB", "99999999999999TB"} {
		if _, err := parseSSDSize(s); err == nil {
			t.Fatal("accepted", s)
		}
	}
}
