//go:build hip && linux && amd64

package main

import (
	"encoding/csv"
	"fmt"
	"os"
	"strconv"
	"time"

	"github.com/dyike/perch/internal/model/qwen4"
)

// 各列分别取中位数。TTFT 包含 prefill，不能把这两项相加。
var columns = []string{"prefill_ms", "prefill_tok_s", "ttft_ms", "decode_ms", "decode_tok_s", "tpot_ms", "total_ms", "output_tok_s", "server_predicted_ms", "draft", "accepted"}

func ms(t time.Duration) float64 { return t.Seconds() * 1000 }
func metrics(r qwen4.Result, input, n int) []float64 {
	total := r.First + r.Decode
	row := []float64{ms(r.Prefill), float64(input) / r.Prefill.Seconds(), ms(r.First), ms(r.Decode), 0, 0, ms(total), float64(n) / total.Seconds(), ms(r.ServerDecode), float64(r.Draft), float64(r.Accepted)}
	if n > 1 {
		row[4] = float64(n-1) / r.Decode.Seconds()
		row[5] = ms(r.Decode) / float64(n-1)
	}
	return row
}

type report struct {
	input, n int
	csv      *csv.Writer
}

func (r *report) open(path string) (*os.File, error) {
	f, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return nil, err
	}
	r.csv = csv.NewWriter(f)
	if err = r.csv.Write(append([]string{"engine", "run", "input_tokens", "output_tokens"}, columns...)); err != nil {
		f.Close()
		return nil, err
	}
	return f, nil
}

func (r report) write(name, run string, data []float64) error {
	record := []string{name, run, strconv.Itoa(r.input), strconv.Itoa(r.n)}
	fmt.Printf("%s %s", name, run)
	for i, x := range data {
		value := strconv.FormatFloat(x, 'f', 3, 64)
		if (r.n == 1 && (i == 4 || i == 5)) || (name != "Gufo" && (i == 8 || i > 8 && data[9] == 0)) {
			value = ""
		}
		if value != "" {
			fmt.Printf(" %s=%s", columns[i], value)
		}
		record = append(record, value)
	}
	fmt.Println()
	if r.csv == nil {
		return nil
	}
	if err := r.csv.Write(record); err != nil {
		return err
	}
	r.csv.Flush()
	return r.csv.Error()
}
