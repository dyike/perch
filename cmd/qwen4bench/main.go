//go:build hip && linux && amd64

// qwen4bench compares the local Gufo completion service and Perch on one GPU.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/hip"
	"github.com/dyike/perch/internal/model/qwen4"
)

var client = http.Client{Timeout: 2 * time.Minute}

// 从接收首段文本到接收末段文本计时，避免把服务端的推测解码轮次当成 token。
func gufo(prompt string, input, n int) (qwen4.Result, error) {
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
			if checked && r.First > 0 && (n == 1 || r.Decode > 0) {
				return r, nil
			}
			break
		}
		var event struct {
			Choices []struct{ Text string }
			Timings *struct {
				Prompt    int     `json:"prompt_n"`
				Cached    int     `json:"cache_n"`
				Generated int     `json:"predicted_n"`
				Draft     int     `json:"draft_n"`
				Accepted  int     `json:"draft_n_accepted"`
				Prefill   float64 `json:"prompt_ms"`
				Decode    float64 `json:"predicted_ms"`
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
			if t.Prompt != input || t.Prefill <= 0 || t.Cached != 0 || t.Generated != n {
				return r, fmt.Errorf("unexpected Gufo counts %+v", *t)
			}
			r.Prefill = time.Duration(t.Prefill * float64(time.Millisecond))
			r.ServerDecode = time.Duration(t.Decode * float64(time.Millisecond))
			r.Draft, r.Accepted = t.Draft, t.Accepted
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

func (report report) measure(name string, runs int, p *hip.Packed, run func() (qwen4.Result, error)) (qwen4.Result, error) {
	n := report.n
	samples := make([][]float64, len(columns))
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
				fmt.Printf(" device_experts_mib=%.1f allocated_mib=%.1f", float64(p.DeviceExpertBytes())/(1<<20), float64(p.DeviceExpertAllocated())/(1<<20))
				fmt.Printf(" first_run_ms=%.3f registered_mib=%.1f", float64(r.First+r.Decode)/1e6, float64(p.RegisteredBytes())/(1<<20))
				fmt.Printf(" ids=%v expert_hits=%d/%d upload=%.1f MiB/position", r.IDs, p.Hits-hits, p.Requests-requests, float64(p.Uploaded-uploaded)/(1<<20)/float64(report.input+n-1))
			}
			fmt.Println()
			continue
		}
		if !slices.Equal(ref.IDs, r.IDs) || r.Text != ref.Text {
			return r, fmt.Errorf("%s output changed: %q", name, r.Text)
		}
		row := metrics(r, report.input, n)
		for j, v := range row {
			samples[j] = append(samples[j], v)
		}
		if p != nil {
			fmt.Printf("expert_hits=%d/%d upload=%.1f MiB/position ", p.Hits-hits, p.Requests-requests, float64(p.Uploaded-uploaded)/(1<<20)/float64(report.input+n-1))
		}
		if err := report.write(name, fmt.Sprintf("run=%d", i), row); err != nil {
			return r, err
		}
	}
	med := make([]float64, len(columns))
	for j := range med {
		med[j] = median(samples[j])
	}
	if err := report.write(name, "median", med); err != nil {
		return ref, err
	}
	return ref, nil
}

func bench() (resultErr error) {
	dir := flag.String("dir", filepath.Join(os.Getenv("HOME"), "gufo/models/qwen4-35b-a3b/UD-Q4_K_XL"), "directory with both GGUF shards")
	whole := flag.Bool("decode-graph", false, "capture the full decode step")
	depth := flag.Int("mtp-depth", 0, "MTP candidate limit (0 automatic, 1-3 manual)")
	mtp := flag.Bool("mtp", false, "experimental MTP verification")
	deviceDecode := flag.Bool("device-decode", false, "use device KV and residuals during decode")
	kernel := flag.String("kernel", "build/quant.hsaco", "HIP code object")
	prompt := flag.String("prompt", "Hello", "plain text prompt")
	csvPath := flag.String("csv", "", "new CSV file for stage metrics")
	n := flag.Int("tokens", 16, "generated tokens")
	runs := flag.Int("runs", 3, "measurements after one warmup")
	registered := flag.Int("register-mib", 0, "also benchmark lazy registration of read-only GGUF experts beyond the device cache (MiB)")
	cache := flag.Int("cache-mib", -1, "expert device cache MiB (-1 targets all routed weights, 0 disables)")
	diagnose := flag.Bool("probe-prefix", false, "only compare scores after the fixed eight-token Hello prefix")
	only := flag.Bool("resident-only", false, "measure only the final requested expert cache configuration")
	tiles := flag.Bool("q8-tiles", true, "prepare tiled Q8 matrices for mixed prefill")
	halfDown := flag.Bool("half-down", false, "consume paired FP16 activations directly in Q5_K/Q6_K expert Down")
	pair := flag.Bool("pair-experts", false, "use experimental fused FP16 gate/up with preloaded experts")
	mmq := flag.Bool("mmq", false, "use experimental integer WMMA for full Q4_K/Q5_K expert tiles")
	dot := flag.Bool("dot-experts", true, "use int8 activation dot products for wide mixed prefill")
	hostMix := flag.Bool("host-mix", false, "return mixed hidden vectors to the host between layers")
	hostPLE := flag.Bool("host-ple", false, "use the original host PLE gate and convolution")
	wmma := flag.Bool("wmma", true, "use mixed precision for wide Q8 prefill (may change token IDs)")
	batch := flag.Int("prefill-batch", 0, "prefill positions per pass, 0 uses maximum")
	router := flag.Bool("compare-router", false, "also measure a separate expert routing projection")
	state := flag.Bool("compare-state", false, "compare per-position and batched GPU recurrence with identical projections")
	prefill := flag.Bool("compare-prefill", false, "compare serial and batched GPU prefill")
	graphs := flag.Bool("compare-graphs", false, "compare GPU graph replay")
	argmax := flag.Bool("compare-argmax", false, "compare full logits readback and GPU argmax")
	transfers := flag.Bool("compare-transfers", false, "compare staged copies, mapped buffers and GPU DeltaNet")
	kernels := flag.Bool("compare-kernels", false, "compare generic, specialized and GPU residual mixing paths")
	split := flag.Bool("compare-split", false, "also benchmark GPU projections with host-side mixing")
	compare := flag.Bool("gufo", true, "compare with local Gufo on port 8732")
	flag.Parse()
	// 历史对照中有逐位置路径，统一用 FP32 避免把精度变化当成执行错误。
	if *prefill || *kernels || *split || *transfers || *diagnose {
		*wmma = false
	}
	if *batch < 0 || *batch > compute.MaxPrefillBatch || *n < 1 || *n > qwen4.MaxContext || *runs < 1 || *cache < -1 || *cache > 32768 || *registered < 0 || *registered > 32768 {
		return fmt.Errorf("invalid token count, runs or cache size")
	}
	m, err := qwen4.Open(*dir)
	if err != nil {
		return err
	}
	defer m.Close()
	m.DeviceDecode = *deviceDecode
	if *whole && (*mtp || !*deviceDecode || *registered != 0 || *cache != -1 || !*only || *diagnose) {
		return fmt.Errorf("-decode-graph requires ordinary -device-decode -resident-only with full preload")
	}
	if *depth < 0 || *depth > 3 || !*mtp && *depth != 0 {
		return fmt.Errorf("-mtp-depth requires MTP and a value from 0 to 3")
	}
	m.MTP, m.MTPDepth = *mtp, *depth
	m.PrefillBatch = *batch
	var ids []int
	report := report{n: *n}
	var reference qwen4.Result
	if !*diagnose {
		ids, err = m.Encode(*prompt)
		if err != nil {
			return err
		}
		if len(ids)+*n-1 > qwen4.MaxContext {
			return fmt.Errorf("prompt and generation exceed context")
		}
		report.input = len(ids)
		if *csvPath != "" {
			file, err := report.open(*csvPath)
			if err != nil {
				return err
			}
			defer file.Close()
		}
		fmt.Printf("prompt=%q input=%d tokens=%d cache=%d MiB runs=%d gufo=%t compare_split=%t compare_kernels=%t compare_transfers=%t compare_argmax=%t compare_graphs=%t compare_prefill=%t compare_state=%t compare_router=%t register_mib=%d prefill_batch=%d wmma=%t\n", *prompt, len(ids), *n, *cache, *runs, *compare, *split, *kernels, *transfers, *argmax, *graphs, *prefill, *state, *router, *registered, *batch, *wmma)
		if *compare {
			reference, err = report.measure("Gufo", *runs, nil, func() (qwen4.Result, error) { return gufo(*prompt, len(ids), *n) })
			if err != nil {
				return err
			}
		}
	}
	p, err := hip.OpenPacked(*kernel)
	if err != nil {
		return err
	}
	defer func() { resultErr = errors.Join(resultErr, p.Close()) }()
	p.WMMA = *wmma
	p.HostPLE = *hostPLE
	m.HostMix = *hostMix
	p.DotExperts = *dot && *wmma
	if (*pair || *halfDown) && (!p.DotExperts || *cache != -1 || !*only || *registered != 0) {
		return fmt.Errorf("paired experts require -wmma -dot-experts -resident-only -cache-mib=-1 -register-mib=0")
	}
	p.HalfDown = *halfDown
	p.PairExperts = *pair || p.HalfDown
	p.MMQ = *mmq && p.DotExperts
	fmt.Printf("dot_experts=%t mmq=%t pair_experts=%t half_down=%t\n", p.DotExperts, p.MMQ, p.PairExperts, p.HalfDown)
	if err := m.Prepare(p); err != nil {
		return err
	}
	if *tiles && p.WMMA && len(ids) > 8 && (*batch == 0 || *batch > 8) {
		start := time.Now()
		size, err := p.PrepareTiles(m.DenseQ8())
		if err != nil {
			return err
		}
		fmt.Printf("q8_tiles_mib=%.2f q8_prepare_ms=%.3f\n", float64(size)/(1<<20), float64(time.Since(start))/1e6)
	}
	if *diagnose {
		if err := p.SetMapped(true); err != nil {
			return err
		}
		return probe(m, *compare)
	}
	run := func() (qwen4.Result, error) { return m.RunIDs(ids, *n) }
	type variant struct {
		splitRouter                                     bool
		serialState                                     bool
		serial                                          bool
		graph                                           bool
		greedy                                          bool
		suffix                                          string
		generic, splitMix, splitMoE, splitDelta, mapped bool
	}
	var paths []variant
	if *kernels {
		paths = append(paths, variant{suffix: "-generic", generic: true, splitMix: true, splitDelta: true}, variant{suffix: "-specialized", splitMix: true, splitDelta: true})
	}
	if *split {
		paths = append(paths, variant{suffix: "-split", splitMoE: true, splitDelta: true})
	}
	if *kernels || *split || *transfers {
		paths = append(paths, variant{suffix: "-copy", splitDelta: true})
	}
	if *transfers {
		paths = append(paths, variant{suffix: "-mapped", splitDelta: true, mapped: true})
	}
	if *argmax || *transfers {
		paths = append(paths, variant{suffix: "-logits", mapped: true})
	}
	if *prefill {
		paths = append(paths, variant{suffix: "-serial", mapped: true, greedy: true, serial: true})
	}
	if *state {
		paths = append(paths, variant{suffix: "-step", mapped: true, greedy: true, serialState: true})
	}
	if *router {
		paths = append(paths, variant{suffix: "-split-router", mapped: true, greedy: true, splitRouter: true})
	}
	paths = append(paths, variant{mapped: true, greedy: true})
	if *graphs {
		paths = append(paths, variant{suffix: "-graph", mapped: true, greedy: true, graph: true})
	}
	var base qwen4.Result
	for _, mode := range []string{"base", "cache", "registered"} {
		name := "Perch"
		if mode == "cache" {
			if *cache == 0 {
				continue
			}
			if *cache == -1 {
				start := time.Now()
				if *mtp {
					if err := p.SetMapped(true); err != nil {
						return err
					}
				}
				prepare := p.PrepareExperts
				if *whole {
					prepare = p.PrepareDecodeExperts
				}
				budget, eager, err := prepare(m.RoutedMatrices(), qwen4.RoutedExpertCount)
				if err != nil {
					return err
				}
				fmt.Printf("expert_target_mib=%d eager=%t prepare_ms=%.3f\n", budget>>20, eager, float64(time.Since(start))/1e6)
				if p.PairExperts && !eager {
					return fmt.Errorf("paired experts require full preload")
				}
			} else if err := p.CacheExperts(uintptr(*cache) << 20); err != nil {
				return err
			}
			name += "-cache"
		}
		if mode == "registered" {
			if *registered == 0 {
				continue
			}
			if err := p.RegisterExperts(uintptr(*registered) << 20); err != nil {
				return err
			}
			if *cache != 0 {
				name += "-cache"
			}
			name += "-registered"
			fmt.Printf("registration budget=%d MiB\n", *registered)
		}
		if *only && ((mode == "base" && (*cache != 0 || *registered != 0)) || (mode == "cache" && *registered != 0)) {
			continue
		}
		if *whole {
			if len(paths) != 1 {
				return fmt.Errorf("whole decode graph requires -resident-only -device-decode and no path comparisons")
			}
			if err := p.SetMapped(true); err != nil {
				return err
			}
			if err := m.EnableDecodeGraph(); err != nil {
				return err
			}
		}
		for _, path := range paths {
			label := name + path.suffix
			if err := p.SetMapped(path.mapped); err != nil {
				return err
			}
			p.SerialState = path.serialState
			p.Graphs = path.graph
			m.SplitRouter = path.splitRouter
			m.SerialPrefill = path.serial
			m.ReadLogits = !path.greedy
			m.SplitDelta = path.splitDelta
			p.Generic, m.SplitMix, m.SplitMoE = path.generic, path.splitMix, path.splitMoE
			current, err := report.measure(label, *runs, p, run)
			if err != nil {
				return err
			}
			if *whole {
				launches, syncs := p.DecodeStats()
				fmt.Printf("graph_launches=%d graph_syncs=%d\n", launches, syncs)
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
