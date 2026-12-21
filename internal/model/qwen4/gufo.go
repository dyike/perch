package qwen4

import (
	"slices"
	"time"

	"github.com/dyike/perch/internal/compute"
)

// Gufo v0.43.0 单请求贪心模式。每个深度单独记录可观察的命中和首次拒绝。
// 热身、后续请求和前缀复用均从新的统计开始。
type gufoPolicy struct {
	copyRows, copyStreak            int
	hits, misses                    [7]float32
	rejected                        [7]bool
	retry                           int
	started                         bool
	cooldown, wins                  int
	requestStart, resume, copyStart int
	// 只索引已提交的历史。桶内通过位置倒序串联，碰撞由逐词比较排除。
	heads, previous []uint32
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
	for i := 0; i < min(proposed, accepted+1, len(p.hits)); i++ {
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

// 命中至少需要五个相同词元。只按末三个词元截取最近 16 项，
// 会让常见的标点组合挤掉更早的长匹配。
func suffixBucket(key [5]int) uint32 {
	var h uint32
	for _, v := range key {
		h = h*16777619 ^ uint32(v)
	}
	return (h ^ (h >> 16)) & 65535
}

// 每个请求的 history 只追加已验证的词元，chain 仅用于查询。
func (p *gufoPolicy) indexHistory(source []int, key [5]int) int {
	if p.heads == nil || len(source) < len(p.previous) {
		p.heads = make([]uint32, 65536)
		p.previous = make([]uint32, 5, len(source)+256)
	}
	for j := len(p.previous); j < len(source); j++ {
		b := suffixBucket([5]int(source[j-5 : j]))
		p.previous = append(p.previous, p.heads[b])
		p.heads[b] = uint32(j)
	}
	return int(p.heads[suffixBucket(key)])
}

// 只在本次回答中取匹配后缀，复制源可以在提示里。
func (p *gufoPolicy) lookup043(history, chain []int, room, minimum int) []int {
	if len(history) == 0 || len(chain) == 0 || room < minimum {
		return nil
	}
	source := history[:len(history)-1]
	context := len(source) + len(chain)
	limit := min(64, context-p.requestStart)
	if limit < 5 || len(source) < 6 {
		return nil
	}
	at := func(i int) int {
		if i < len(source) {
			return source[i]
		}
		return chain[i-len(source)]
	}
	best, start, seen := 0, 0, 0
	openingStart, matches := 0, 0
	consensus := true
	j := len(source) - 1
	indexed := len(source) >= 4096
	if indexed {
		var key [5]int
		for i := range key {
			key[i] = at(context - 5 + i)
		}
		j = p.indexHistory(source, key)
	}
	previous := func(j int) int {
		if indexed {
			return int(p.previous[j])
		}
		return j - 1
	}
	for ; j >= 5 && seen < 16; j = previous(j) {
		k := 0
		for k < min(j, limit) && source[j-1-k] == at(context-1-k) {
			k++
		}
		if k < 5 {
			continue
		}
		seen++
		resume := p.resume > 0 && j+8 >= p.resume && j <= p.resume+512
		// 短开头只允许唯一匹配，或至少三个匹配给出相同的完整续文。
		// 后者可提前一词开始，避免对重复输入反复运行草稿层。
		if k < 12 && k == context-p.requestStart && j+room <= p.requestStart {
			matches++
			if openingStart > 0 && !slices.Equal(source[j:j+room], source[openingStart:openingStart+room]) {
				consensus = false
			}
			openingStart = j
		}
		if k > best && (k >= 12 || resume && k >= 5) {
			best, start = k, j
			if best == limit {
				break
			}
		}
	}
	if best == 0 && matches == seen && (matches == 1 && limit >= 6 || matches >= 3 && consensus) {
		start, best = openingStart, limit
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

// 纯历史复制连续两轮填满并全部接受，下一轮翻倍。神经草稿始终最多七词。
func (p *gufoPolicy) observeWidth(rows, accepted int) {
	width := max(8, p.copyRows)
	if accepted < rows-1 {
		p.copyRows, p.copyStreak = 8, 0
		return
	}
	if rows >= width {
		p.copyStreak++
		if p.copyStreak >= 2 {
			p.copyRows, p.copyStreak = min(2*width, compute.MaxCopyRows), 0
		}
	}
}

// 首轮还没有足够的回答历史。把已选出的首词和提示末尾拼成八词后缀，
// 只在最近 4096 词中有至少四段互不重叠的相同续文时提出候选。
// 任一匹配不完整或续文有分歧就交给神经草稿，候选仍由主干验证。
func (p *gufoPolicy) openingCopy(history []int, room int) []int {
	const keyLen = 8
	end := len(history) - 1
	if room < 3 || end < 4*(keyLen+room) {
		return nil
	}
	key := history[len(history)-keyLen:]
	for _, id := range key {
		if id >= 248044 {
			return nil
		}
	}
	start, hits, boundary := 0, 0, end
	for j := end; j >= max(0, end-4096)+keyLen; j-- {
		if history[j-1] != key[keyLen-1] || !slices.Equal(history[j-keyLen:j], key) {
			continue
		}
		if j+room > end {
			return nil
		}
		if start == 0 {
			start = j
			for _, id := range history[j : j+room] {
				if id >= 248044 {
					return nil
				}
			}
		} else if !slices.Equal(history[start:start+room], history[j:j+room]) {
			return nil
		}
		if j+room <= boundary {
			hits++
			boundary = j - keyLen
		}
	}
	if hits < 4 {
		return nil
	}
	p.copyStart = start
	return history[start : start+room]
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
	structured := false
	var tail []int
	if lookup {
		copyLimit := limit
		if s.Gufo043 && policy.copyRows > 8 {
			if gpu, ok := s.gpu.(wideCopier); ok && gpu.CanVerifyCopy() {
				copyLimit = min(remaining-1, policy.copyRows-1)
			}
		}
		tail = find(history, chain, copyLimit, 3)
		if len(tail) == 0 && s.Gufo043 {
			tail = sequenceDraft(history[policy.requestStart:], min(copyLimit, 7), s.tokens)
			structured = len(tail) > 0
		}
	} else if s.Gufo043 {
		tail = policy.openingCopy(history, limit)
	}
	if len(tail) > 0 {
		if _, err := s.draft.predict(hidden, chain, true); err != nil {
			return nil, err
		}
		copied = len(tail)
		chain = append(chain, tail...)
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
	if !structured {
		r.Copied += copied
	}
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
			if !structured {
				policy.observeCopy(copied, max(0, accepted-neural))
			}
			if neural == 0 && !structured {
				policy.observeWidth(len(chain), accepted)
			}
		}
		// 复制失败不归因于神经预测，成功复制计入连续命中。
		policy.observe(accepted, max(neural, accepted), base)
		policy.track(accepted, neural)
	}
	return x, err
}
