//go:build hip && linux && amd64

package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/dyike/perch/internal/model/qwen4"
)

const quote = " \""
const newWord = " new"

// 对比同一位置的对数概率差。两个候选共享归一化分母，相减就得到原始分数差。
func probeGufo(prompt string, prefix []string, n int) error {
	body, err := json.Marshal(map[string]any{"model": "qwen4-35b-a3b", "prompt": prompt, "temperature": 0, "cache_prompt": false, "max_tokens": n, "logprobs": 5})
	if err != nil {
		return err
	}
	resp, err := client.Post("http://127.0.0.1:8732/v1/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("Gufo probe: %s", resp.Status)
	}
	var result struct {
		Choices []struct {
			Logprobs struct {
				Tokens []string
				Top    []map[string]float64 `json:"top_logprobs"`
			}
		}
		Timings struct {
			Prompt int `json:"prompt_n"`
			Draft  int `json:"draft_n"`
			Cached int `json:"cache_n"`
		}
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		return err
	}
	k := len(prefix)
	if len(result.Choices) != 1 || result.Timings.Prompt != 8-k || result.Timings.Cached != 0 {
		return fmt.Errorf("unexpected Gufo prompt counts %+v", result.Timings)
	}
	l := result.Choices[0].Logprobs
	if len(l.Tokens) <= k || len(l.Top) <= k || !slices.Equal(l.Tokens[:k], prefix) {
		return fmt.Errorf("Gufo prefix or logprobs changed: %q", l.Tokens)
	}
	q, okQ := l.Top[k][quote]
	w, okW := l.Top[k][newWord]
	if !okQ || !okW {
		return fmt.Errorf("missing candidate in top 5: %v", l.Top[k])
	}
	fmt.Printf("Gufo prompt=%d generated=%d draft=%d winner=%q quote=%.6f new=%.6f delta=%+.6f\n", result.Timings.Prompt, len(l.Tokens), result.Timings.Draft, l.Tokens[k], q, w, q-w)
	return nil
}

func probe(m *qwen4.Model, compare bool) error {
	ids := []int{9419, 11, 353, 2688, 4313, 310, 958, 279}
	pieces := make([]string, len(ids))
	for i, id := range ids {
		pieces[i] = m.Decode([]int{id})
	}
	fmt.Printf("prefix=%q ids=%v delta=logP(quote)-logP(new)\n", strings.Join(pieces, ""), ids)
	if compare {
		// 两端都测生成 16 个和恰好到达第 8 个位置的请求，避免把请求长度与前缀长度混为一谈。
		for _, trial := range []struct{ k, n int }{{1, 16}, {1, 8}, {8, 16}, {8, 1}} {
			if err := probeGufo(strings.Join(pieces[:trial.k], ""), pieces[trial.k:], trial.n); err != nil {
				return err
			}
		}
	}
	scores, err := m.Scores(ids)
	if err != nil {
		return err
	}
	best := slices.Max(scores)
	var sum float64
	for _, v := range scores {
		sum += math.Exp(float64(v) - float64(best))
	}
	logZ := float64(best) + math.Log(sum)
	// 词表中的前导空格由字节编码表示，按解码后的完整片段查找。
	q, w := -1, -1
	for i := range scores {
		switch m.Decode([]int{i}) {
		case quote:
			q = i
		case newWord:
			w = i
		}
	}
	if q < 0 || w < 0 {
		return fmt.Errorf("probe tokens missing")
	}
	fmt.Printf("Perch winner=%q quote=%.6f new=%.6f delta=%+.6f\n", m.Decode([]int{slices.Index(scores, best)}), float64(scores[q])-logZ, float64(scores[w])-logZ, scores[q]-scores[w])
	return nil
}
