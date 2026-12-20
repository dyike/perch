package main

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

func parseSSDSize(value string) (int64, error) {
	text := strings.ToUpper(strings.TrimSpace(value))
	split := 0
	for split < len(text) && text[split] >= '0' && text[split] <= '9' {
		split++
	}
	unit := map[string]int64{"": 1, "B": 1, "MB": 1e6, "GB": 1e9, "TB": 1e12, "MIB": 1 << 20, "GIB": 1 << 30, "TIB": 1 << 40}[strings.TrimSpace(text[split:])]
	n, err := strconv.ParseInt(text[:split], 10, 64)
	if err != nil || n <= 0 || unit == 0 || n > math.MaxInt64/unit {
		return 0, fmt.Errorf("invalid -ssd-cache-size %q (try 100GB or 100GiB)", value)
	}
	return n * unit, nil
}
