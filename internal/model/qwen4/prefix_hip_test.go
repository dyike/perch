//go:build hip && linux && amd64

package qwen4

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

// Linux counts storage reads separately from page-cache hits.
func prefixReadBytes(t *testing.T) int64 {
	t.Helper()
	data, err := os.ReadFile("/proc/self/io")
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		if value, ok := strings.CutPrefix(line, "read_bytes: "); ok {
			n, err := strconv.ParseInt(value, 10, 64)
			if err != nil {
				t.Fatal(err)
			}
			return n
		}
	}
	t.Fatal("missing read_bytes in /proc/self/io")
	return 0
}

func TestPrefixSSD(t *testing.T) {
	dir := os.Getenv("PERCH_SSD_DIR")
	if dir == "" {
		t.Skip("run scripts/test-context --ssd")
	}
	m := openMTP(t)
	m.GufoMTP, m.ReusePrefix = true, true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(err, len(base))
	}
	ids := slices.Repeat(base, MaxContext/256)
	if err := m.EnableSSDCache(dir, 0); err != nil {
		t.Fatal(err)
	}
	var cold, save time.Duration
	prev := 0
	for _, size := range []int{131072, 262144, 524288, 1048576} {
		end := size - 64
		prompt := ids[:end]
		prefix := prompt[:end-16]
		if read := os.Getenv("PERCH_SSD_READ"); read != "" {
			if read != strconv.Itoa(size) {
				continue
			}
			files, err := os.ReadDir(m.ssdPath)
			if err != nil {
				t.Fatal(err)
			}
			for _, file := range files {
				f, err := os.Open(filepath.Join(m.ssdPath, file.Name()))
				if err != nil {
					t.Fatal(err)
				}
				err = unix.Fadvise(int(f.Fd()), 0, 0, unix.FADV_DONTNEED)
				f.Close()
				if err != nil {
					t.Fatal(err)
				}
			}
			before := prefixReadBytes(t)
			r, err := m.RunIDs(prompt, 16)
			physical := prefixReadBytes(t) - before
			if err != nil || r.SSDError != nil || r.SSDLoad == 0 || r.Cached != len(prefix) || len(r.IDs) != 16 {
				t.Fatal("resume", size, err, r.SSDError, r.Cached, r.IDs)
			}
			fmt.Printf("SSDREAD,%d,%d,%.3f,%.3f,%d,%d,%d,%d\n", size, r.Cached, r.SSDLoad.Seconds(), r.First.Seconds(), r.IDs[0], r.Draft, r.Accepted, physical)
			return
		}
		r, err := m.RunIDs(prefix, 1)
		if err != nil || r.Cached != prev {
			t.Fatal("cold", size, err, r.Cached, prev)
		}
		if r.SSDError != nil || r.SSDSave == 0 {
			t.Fatal("snapshot", size, r.SSDError)
		}
		cold += r.First - r.SSDSave
		save += r.SSDSave
		info, err := scanPrefixes(m.ssdPath)
		if err != nil {
			t.Fatal(err)
		}
		r, err = m.RunIDs(prompt, 1)
		if err != nil || r.Cached != len(prefix) {
			t.Fatal("suffix", size, err, r.Cached)
		}
		cold += r.First
		fmt.Printf("SSDWRITE,%d,%d,%.3f,%.3f,%d,%.3f,%d\n", size, end, cold.Seconds(), save.Seconds(), info.total, r.First.Seconds(), r.IDs[0])
		prev = end
	}
}

// Compare a non-aligned prefix, a changed suffix and an exact retry. Run a
// different prompt between requests to overwrite both KV and recurrent state.
func TestPrefixRoundTrip(t *testing.T) {
	if os.Getenv("PERCH_SSD_DIR") == "" {
		t.Skip("run scripts/test-context --ssd")
	}
	m := openMTP(t)
	m.GufoMTP, m.ReusePrefix = true, true
	if err := m.PrepareMixed(); err != nil {
		t.Fatal(err)
	}
	base, err := m.Encode(os.Getenv("PERCH_CONTEXT_PROMPT"))
	if err != nil || len(base) != 256 {
		t.Fatal(err, len(base))
	}
	ids := slices.Repeat(base, 17)[:4099]
	suffix := append(slices.Clone(ids), base[70:87]...)
	run := func(prompt []int, n int) Result {
		t.Helper()
		r, err := m.RunIDs(prompt, n)
		if err != nil || r.SSDError != nil || len(r.IDs) != n {
			t.Fatal(err, r.SSDError, r.IDs)
		}
		return r
	}
	compare := func(r, ref Result) {
		t.Helper()
		if r.Cached != len(ids) || r.SSDLoad <= 0 || r.SSDSave != 0 || !slices.Equal(r.IDs, ref.IDs) || r.Draft != ref.Draft || r.Accepted != ref.Accepted {
			t.Fatalf("restored %+v vs reference %+v", r, ref)
		}
	}
	run(ids, 1)
	appended := run(suffix, 16)
	m.ClearPrefix()
	ref := run(ids, 16)
	if err = m.EnableSSDCache(t.TempDir(), 0); err != nil {
		t.Fatal(err)
	}
	if r := run(ids, 16); r.SSDSave == 0 || !slices.Equal(ref.IDs, r.IDs) {
		t.Fatal("miss", r)
	}
	run(base[4:27], 1)
	compare(run(ids, 16), ref)
	run(base[4:27], 1)
	compare(run(suffix, 16), appended)
	// A different document must not replace the first one.
	other := slices.Clone(ids)
	other[0] = base[31]
	if other[0] == ids[0] {
		other[0]++
	}
	b := run(other, 16)
	if b.Cached != 0 || b.SSDSave == 0 {
		t.Fatal("B miss", b)
	}
	compare(run(ids, 16), ref)
	compare(run(other, 16), b)
	// Diverge after the first batch. The shared KV block is immutable.
	branch := slices.Repeat(base, 33)
	branch[4096]++
	r := run(branch, 16)
	if r.Cached != 4096 || r.SSDSave == 0 {
		t.Fatal("branch", r)
	}
	d, err := scanPrefixes(m.ssdPath)
	if err != nil {
		t.Fatal(err)
	}
	if len(d.records) != 6 || len(d.sizes) != 6 {
		t.Fatal("unexpected chunk count", len(d.records), len(d.sizes))
	}
	t.Logf("A/B/A and branch: %d records, %d KV chunks, %d bytes", len(d.records), len(d.sizes), d.total)
	run(other, 16)
	retry := run(branch, 16)
	if retry.Cached != len(branch) || !slices.Equal(r.IDs, retry.IDs) || retry.Accepted != r.Accepted {
		t.Fatal("branch replay", retry)
	}
}
