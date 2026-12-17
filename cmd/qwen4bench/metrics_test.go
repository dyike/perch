//go:build hip && linux && amd64

package main

import (
	"encoding/csv"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

func TestStageMetrics(t *testing.T) {
	// 四个输出只有三个解码间隔。TTFT 中已经包括预填充的 80 ms。
	r := qwen4.Result{Prefill: 80 * time.Millisecond, First: 100 * time.Millisecond, Decode: 150 * time.Millisecond, ServerDecode: 140 * time.Millisecond, Draft: 3, Accepted: 2}
	got := metrics(r, 8, 4)
	want := []float64{80, 100, 100, 150, 20, 50, 250, 16, 140, 3, 2}
	if !slices.Equal(got, want) {
		t.Fatalf("got %v", got)
	}
}

func TestSingleOutputCSV(t *testing.T) {
	path := filepath.Join(t.TempDir(), "stages.csv")
	report := report{input: 8, n: 1}
	f, err := report.open(path)
	if err != nil {
		t.Fatal(err)
	}
	row := metrics(qwen4.Result{Prefill: time.Second, First: time.Second}, 8, 1)
	if err = report.write("Perch", "median", row); err != nil {
		t.Fatal(err)
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	f, err = os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	records, err := csv.NewReader(f).ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(records) != 2 || records[1][8] != "" || records[1][9] != "" || records[1][10] != "1000.000" || records[1][12] != "" {
		t.Fatalf("bad single-token report %v", records)
	}
}
