package qwen4

import "time"

// Gufo v0.43.0 单请求贪心模式。每个深度单独记录可观察的命中和首次拒绝。
// 热身、后续请求和前缀复用均从新的统计开始。
type gufoPolicy struct {
	hits, misses                    [7]float32
	rejected                        [7]bool
	retry                           int
	started                         bool
	cooldown, wins                  int
	requestStart, resume, copyStart int
}

// floor 决定当前候选是否值得验证，gate 决定是否再猜一个。
// 只放宽从一词扩到两词的条件，避免误猜后继续向更深处累积无效候选。
func (p *gufoPolicy) thresholds(adaptive bool, depth int) (floor, gate float32) {
	if !adaptive {
		return 0, .75
	}
	if depth == 1 {
		if p.cooldown > 0 {
			return .30, .90
		}
		if p.wins >= 2 && p.hits[1] > 0 && !p.rejected[1] {
			return .10, .50
		}
	}
	return .10, .75
}

// 只观察神经草稿。命中后单候选被拒绝时，短暂收紧三轮。
// 冷启动和长链拒绝保留原续猜门槛，避免误伤下一轮的高置信候选。
func (p *gufoPolicy) track(accepted, neural int) {
	if neural == 0 {
		return
	}
	if neural == 1 && accepted == 0 && p.wins > 0 {
		p.cooldown = 3
	}
	if accepted >= neural {
		p.wins++
	} else {
		p.wins = 0
	}
}

func (p *gufoPolicy) observe(accepted, proposed, context int) {
	if proposed == 0 {
		return
	}
	for i := 0; i < min(proposed, accepted+1); i++ {
		if p.hits[i]+p.misses[i] == 0 {
			p.hits[i], p.misses[i] = 1.5, .5
		}
		p.hits[i] *= .75
		p.misses[i] *= .75
		if i < accepted {
			p.hits[i]++
		} else {
			p.misses[i]++
			p.rejected[i] = true
		}
	}
	// 参照 mtp_costs.hpp 的单请求相对成本，仅用于决定是否暂停推测。
	// 超过当前成本表的测量范围后保留末端值。
	short := [8]float32{38.5, 47.3, 56.1, 65.7, 74.1, 82.2, 89.7, 96.8}
	long := [8]float32{39.7, 49.3, 59.8, 69.7, 79.1, 89.1, 98.6, 108.8}
	cost := func(i int) float32 { return short[i] + float32(min(context, 4096))/4096*(long[i]-short[i]) }
	survival, expected := float32(1), float32(1)
	for i, h := range p.hits {
		prob := float32(.75)
		if h > 0 {
			prob = h / (h + p.misses[i])
			// 只有命中时先保持乐观，直到见到该深度第一次拒绝。
			if !p.rejected[i] {
				prob = 1
			}
		}
		survival *= prob
		expected += survival
		if expected*cost(0) > cost(i+1) {
			return
		}
	}
	p.retry = 16
}

// 已确认的历史才可作为复制源。允许先猜一个词，再用它和前文匹配。
func gufoLookup(history, chain []int, room, minimum int) []int {
	const match = 12
	if room < minimum || len(history) == 0 || len(chain) == 0 || len(chain) > match {
		return nil
	}
	// history 包含本轮起点，chain[0] 也是这个词。复制源不包含本轮起点。
	source := history[:len(history)-1]
	if len(source) < match+minimum {
		return nil
	}
	var suffix [match]int
	n := copy(suffix[:], source[len(source)-(match-len(chain)):])
	copy(suffix[n:], chain)
	longest, end := match-1, 0
	for j := len(source) - minimum; j >= match; j-- {
		k := 0
		for k < match && source[j-1-k] == suffix[match-1-k] {
			k++
		}
		if k < match {
			continue
		}
		for k < j && k < 32 && source[j-1-k] == source[len(source)+len(chain)-1-k] {
			k++
		}
		if k > longest {
			longest, end = k, j
		}
	}
	if end == 0 {
		return nil
	}
	out := source[end:min(len(source), end+room)]
	for i, id := range out {
		if id >= 248044 {
			out = out[:i]
			break
		}
	}
	if len(out) < minimum {
		return nil
	}
	return out
}

// 0.43.0 的单请求贪心历史匹配。只在本次回答中取匹配后缀，复制源可以在提示里。
// 三词键最多检查最近 16 次出现。上次复制至少命中一半时，允许在附近恢复复制。
func (p *gufoPolicy) lookup043(history, chain []int, room, minimum int) []int {
	if len(history) == 0 || len(chain) == 0 || room < minimum {
		return nil
	}
	source := history[:len(history)-1]
	context := len(source) + len(chain)
	limit := min(64, context-p.requestStart)
	if limit < 3 {
		return nil
	}
	at := func(i int) int {
		if i < len(source) {
			return source[i]
		}
		return chain[i-len(source)]
	}
	best, start, seen := 0, 0, 0
	for j := len(source) - 1; j >= 3 && seen < 16; j-- {
		k := 0
		for k < min(j, limit) && source[j-1-k] == at(context-1-k) {
			k++
		}
		if k < 3 {
			continue
		}
		seen++
		resume := p.resume > 0 && j+8 >= p.resume && j <= p.resume+512
		if k > best && (k >= 12 || resume && k >= 5) {
			best, start = k, j
		}
	}
	if best == 0 {
		return nil
	}
	// 允许周期文本跨过历史末尾，从已提议的词继续复制。
	out := make([]int, 0, room)
	for len(out) < room {
		i := start + len(out)
		var token int
		if i < context {
			token = at(i)
		} else {
			token = out[i-context]
		}
		if token >= 248044 {
			break
		}
		out = append(out, token)
	}
	if len(out) < minimum {
		return nil
	}
	p.copyStart = start
	return out
}

func (p *gufoPolicy) observeCopy(copied, accepted int) {
	if copied == 0 {
		return
	}
	p.resume = 0
	if 2*accepted >= copied {
		p.resume = p.copyStart + accepted
	}
}

func (s *session) gufoStep(id, remaining int, history []int, policy *gufoPolicy, r *Result) (vector, error) {
	start := time.Now()
	chain := []int{id}
	limit := min(remaining-1, 7)
	hidden := s.rows[len(s.rows)-wide:]
	find := gufoLookup
	if s.Gufo043 {
		find = policy.lookup043
		if !policy.started {
			policy.requestStart = len(history) - 1
		}
	}
	lookup := policy.started
	policy.started = true
	if policy.retry > 0 {
		policy.retry--
		h := s.consume(chain)
		if s.err != nil {
			return nil, s.err
		}
		x, _ := s.mix("output_hc", h)
		return x, s.err
	}
	copied := 0
	if lookup {
		if tail := find(history, chain, limit, 3); len(tail) > 0 {
			if _, err := s.draft.predict(hidden, chain, true); err != nil {
				return nil, err
			}
			copied = len(tail)
			chain = append(chain, tail...)
		}
	}
	for copied == 0 && len(chain) <= limit {
		candidate, err := s.draft.predict(hidden, chain[len(chain)-1:], false, history[max(0, len(history)-4):]...)
		if err != nil {
			return nil, err
		}
		r.Draft++
		floor, gate := policy.thresholds(s.adaptiveMTP && !s.Gufo043, len(chain))
		if s.draft.confidence < floor || candidate < 0 || candidate == 248044 || candidate == 248046 {
			r.Skipped++
			break
		}
		chain = append(chain, candidate)
		if lookup {
			tail := find(history, chain, limit+1-len(chain), 1)
			copied = len(tail)
			chain = append(chain, tail...)
		}
		// 先保留本次预测，再决定是否继续。后续预测使用草稿自己的隐藏向量。
		if s.draft.confidence < gate {
			// Qwen4 35B v0.43.0 的 MtpAloneDropProbability。首个候选与历史复制不裁剪。
			if s.Gufo043 && copied == 0 && len(chain) > 2 && s.draft.confidence < .30 {
				chain = chain[:len(chain)-1]
				r.Skipped++
			}
			break
		}
		hidden = s.draft.rows
	}
	r.Copied += copied
	r.Draft += copied
	r.DraftTime += time.Since(start)
	s.draft.pos = s.pos
	if policy.cooldown > 0 {
		policy.cooldown--
	}
	if len(chain) == 1 {
		return s.hidden(id), s.err
	}
	before, base := r.Accepted, s.pos
	x, err := s.verify(chain, r)
	if err == nil {
		accepted := r.Accepted - before
		neural := len(chain) - 1 - copied
		if s.Gufo043 {
			policy.observeCopy(copied, max(0, accepted-neural))
		}
		// 复制失败不归因于神经预测，成功复制计入连续命中。
		policy.observe(accepted, max(neural, accepted), base)
		policy.track(accepted, neural)
	}
	return x, err
}
