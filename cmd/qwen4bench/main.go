//go:build hip && linux && amd64

// qwen4bench compares the local Gufo completion service and Perch on one GPU.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

var client = http.Client{Timeout: 2 * time.Minute}

// 从接收首段文本到接收末段文本计时，避免把服务端的推测解码轮次当成 token。
func gufo(prompt string, n int) (qwen4.Result, error) {
	var r qwen4.Result
	body, err := json.Marshal(map[string]any{"model": "qwen4-35b-a3b", "prompt": prompt, "temperature": 0, "max_tokens": n, "stream": true, "cache_prompt": false, "stream_options": map[string]bool{"include_usage": true}})
	if err != nil {
		return r, err
	}
	start := time.Now()
	resp, err := client.Post("http://127.0.0.1:8732/v1/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return r, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return r, fmt.Errorf("Gufo: %s", resp.Status)
	}
	scan := bufio.NewScanner(resp.Body)
	var first time.Time
	var checked bool
	for scan.Scan() {
		data, ok := strings.CutPrefix(scan.Text(), "data: ")
		if !ok {
			continue
		}
		if data == "[DONE]" {
			if checked && r.Decode > 0 {
				return r, nil
			}
			break
		}
		var event struct {
			Choices []struct{ Text string }
			Timings *struct {
				Prompt    int `json:"prompt_n"`
				Cached    int `json:"cache_n"`
				Generated int `json:"predicted_n"`
				Draft     int `json:"draft_n"`
			}
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return r, err
		}
		if len(event.Choices) > 0 && event.Choices[0].Text != "" {
			now := time.Now()
			if first.IsZero() {
				first = now
				r.First = first.Sub(start)
			}
			r.Decode = now.Sub(first)
			r.Text += event.Choices[0].Text
		}
		if t := event.Timings; t != nil {
			if t.Prompt != 1 || t.Cached != 0 || t.Generated != n {
				return r, fmt.Errorf("unexpected Gufo counts %+v", *t)
			}
			fmt.Printf("Gufo prompt=1 cached=0 generated=%d draft=%d ", n, t.Draft)
			checked = true
		}
	}
	if err := scan.Err(); err != nil {
		return r, err
	}
	return r, fmt.Errorf("incomplete Gufo stream or missing timings")
}

func median(x []float64) float64 {
	slices.Sort(x)
	return (x[len(x)/2] + x[(len(x)-1)/2]) / 2
}

func measure(name string, n, runs int, p *hip.Packed, run func() (qwen4.Result, error)) (qwen4.Result, error) {
	var first, rate, total []float64
	var ref qwen4.Result
	for i := 0; i <= runs; i++ {
		var hits, requests, uploaded uint64
		if p != nil {
			hits, requests, uploaded = p.Hits, p.Requests, p.Uploaded
		}
		r, err := run()
		if err != nil {
			return r, err
		}
		if p != nil && len(r.IDs) != n {
			return r, fmt.Errorf("early stop after %d tokens", len(r.IDs))
		}
		if i == 0 {
			ref = r
			fmt.Printf("%s warmup text=%q", name, r.Text)
			if p != nil {
				fmt.Printf(" ids=%v expert_hits=%d/%d upload=%.1f MiB/token", r.IDs, p.Hits-hits, p.Requests-requests, float64(p.Uploaded-uploaded)/(1<<20)/float64(n))
			}
			fmt.Println()
			continue
		}
		if !slices.Equal(ref.IDs, r.IDs) || r.Text != ref.Text {
			return r, fmt.Errorf("%s output changed: %q", name, r.Text)
		}
		first = append(first, r.First.Seconds()*1000)
		total = append(total, (r.First+r.Decode).Seconds()*1000)
		rate = append(rate, float64(n-1)/r.Decode.Seconds())
		fmt.Printf("%s run=%d first=%.2fms total=%.2fms decode=%.2f tok/s", name, i, first[i-1], total[i-1], rate[i-1])
		if p != nil {
			fmt.Printf(" expert_hits=%d/%d upload=%.1f MiB/token", p.Hits-hits, p.Requests-requests, float64(p.Uploaded-uploaded)/(1<<20)/float64(n))
		}
		fmt.Println()
	}
	fmt.Printf("%s median first=%.2fms total=%.2fms decode=%.2f tok/s\n", name, median(first), median(total), median(rate))
	return ref, nil
}

func bench() error {
	dir := flag.String("dir", filepath.Join(os.Getenv("HOME"), "gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"), "directory with both GGUF shards")
	kernel := flag.String("kernel", "build/quant.hsaco", "HIP code object")
	prompt := flag.String("prompt", "Hello", "one ASCII token")
	n := flag.Int("tokens", 16, "generated tokens")
	runs := flag.Int("runs", 3, "measurements after one warmup")
	cache := flag.Int("cache-mib", 4096, "expert weight cache in MiB, 0 skips cached run")
	split := flag.Bool("compare-split", false, "also benchmark GPU projections with host-side mixing")
	compare := flag.Bool("gufo", true, "compare with local Gufo on port 8732")
	flag.Parse()
	if *n < 2 || *n > qwen4.MaxContext || *runs < 1 || *cache < 0 || *cache > 32768 {
		return fmt.Errorf("invalid token count, runs or cache size")
	}
	m, err := qwen4.Open(*dir)
	if err != nil {
		return err
	}
	defer m.Close()
	id, err := m.Prompt(*prompt)
	if err != nil {
		return err
	}
	fmt.Printf("prompt=%q id=%d tokens=%d cache=%d MiB runs=%d gufo=%t compare_split=%t\n", *prompt, id, *n, *cache, *runs, *compare, *split)
	var reference qwen4.Result
	if *compare {
		reference, err = measure("Gufo", *n, *runs, nil, func() (qwen4.Result, error) { return gufo(*prompt, *n) })
		if err != nil {
			return err
		}
	}
	p, err := hip.OpenPacked(*kernel)
	if err != nil {
		return err
	}
	defer p.Close()
	if err := m.Prepare(p); err != nil {
		return err
	}
	run := func() (qwen4.Result, error) { return m.Run(id, *n) }
	var base qwen4.Result
	for _, cached := range []bool{false, true} {
		name := "Perch"
		if cached {
			if *cache == 0 {
				break
			}
			if err := p.CacheExperts(uintptr(*cache) << 20); err != nil {
				return err
			}
			name += "-cache"
		}
		for _, separate := range []bool{true, false} {
			if separate && !*split {
				continue
			}
			label := name
			if separate {
				label += "-split"
			}
			m.SplitMoE = separate
			current, err := measure(label, *n, *runs, p, run)
			if err != nil {
				return err
			}
			if base.IDs == nil {
				base = current
			}
			if !slices.Equal(base.IDs, current.IDs) {
				return fmt.Errorf("%s changed token IDs", label)
			}
		}
	}
	if *compare {
		fmt.Printf("Perch vs Gufo same text=%t\n", base.Text == reference.Text)
	}
	fmt.Println("Perch token IDs consistent across measured runs")
	return nil
}
func main() {
	if err := bench(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
