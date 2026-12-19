package qwen4

import (
	"context"
	"errors"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/dyike/perch/internal/compute"
)

type sequenceDevice interface {
	UseSequences(slots, positions []int) error
	ReleaseSequence(int) error
	GreedyBatch(compute.PackedMatrix, []float32) ([]int, error)
}

type request struct {
	ctx          context.Context
	prompt       []int
	limit        int
	pieces       chan string
	text         strings.Builder
	result       Result
	err          error
	start, first time.Time
}

type cacheSlot struct {
	s      *session
	prefix []int
	stamp  uint64
	job    *request
}

// Batcher 独占模型和 GPU 队列。HTTP 线程只做分词和消费已确认的输出。
type Batcher struct {
	m          *Model
	gpu        sequenceDevice
	slots      []cacheSlot
	clock      uint64
	tokenizer  sync.Mutex
	queue      chan *request
	stop, done chan struct{}
}

func (m *Model) NewBatcher(size int) (*Batcher, error) {
	gpu, ok := m.gpu.(sequenceDevice)
	if !ok || size < 2 || size > 8 || !m.DeviceDecode || m.MTP || m.decoder != nil || m.SplitDelta || m.SplitMix || m.SplitRouter || m.SplitMoE || m.HostMix || !m.gpu.DevicePrefill() {
		return nil, errors.New("batching requires 2..8 slots and fused greedy GPU decode")
	}
	m.ClearPrefix()
	m.indexed = true
	b := &Batcher{m: m, gpu: gpu, slots: make([]cacheSlot, size), queue: make(chan *request, size), stop: make(chan struct{}), done: make(chan struct{})}
	go b.run()
	return b, nil
}

func (b *Batcher) Capacity() int { return len(b.slots) }
func (b *Batcher) Close()        { close(b.stop); <-b.done }
func (b *Batcher) ChatIDs(messages []Message) ([]int, error) {
	b.tokenizer.Lock()
	defer b.tokenizer.Unlock()
	return b.m.ChatIDs(messages)
}
func (b *Batcher) Generate(ids []int, n int, emit func(string) error) (Result, error) {
	return b.GenerateContext(context.Background(), ids, n, emit)
}
func (b *Batcher) GenerateContext(ctx context.Context, ids []int, n int, emit func(string) error) (Result, error) {
	if len(ids) == 0 || n < 1 || n > MaxContext-len(ids)+1 {
		return Result{}, errors.New("invalid batch lengths")
	}
	for _, id := range ids {
		if id < 0 || id >= len(b.m.tokens) {
			return Result{}, errors.New("invalid token ID")
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	// 最多写 n 次。网络阻塞不会占住 GPU 工作线程。
	j := &request{ctx: ctx, prompt: slices.Clone(ids), limit: n, pieces: make(chan string, n), start: time.Now()}
	select {
	case b.queue <- j:
	case <-ctx.Done():
		return Result{}, ctx.Err()
	case <-b.done:
		return Result{}, errors.New("batcher closed")
	}
	for {
		select {
		case <-ctx.Done():
			return Result{}, ctx.Err()
		case <-b.done:
			return Result{}, errors.New("batcher closed")
		case piece, ok := <-j.pieces:
			if !ok {
				return j.result, j.err
			}
			if emit != nil {
				if err := emit(piece); err != nil {
					return Result{}, err
				}
			}
		}
	}
}

// 优先选择最长的完整前缀，没有匹配时覆盖最久未用的空闲槽。
func (b *Batcher) choose(prompt []int) (int, int) {
	best, matched := -1, 0
	for i, c := range b.slots {
		if c.job != nil {
			continue
		}
		n := len(c.prefix)
		if n >= len(prompt) || !slices.Equal(prompt[:n], c.prefix) {
			n = 0
		}
		if best < 0 || n > matched || n == matched && c.stamp < b.slots[best].stamp {
			best, matched = i, n
		}
	}
	return best, matched
}

func (b *Batcher) admit(j *request) {
	if j.ctx.Err() != nil {
		j.err = j.ctx.Err()
		close(j.pieces)
		return
	}
	i, n := b.choose(j.prompt)
	c := &b.slots[i]
	c.job = j
	if n == 0 {
		if c.s != nil {
			if err := b.gpu.ReleaseSequence(i); err != nil {
				b.finish(i, err)
				return
			}
		}
		c.s = b.m.newSession()
	}
	c.prefix = nil
	j.result.Cached = n
}
func (b *Batcher) finish(i int, err error) {
	c := &b.slots[i]
	j := c.job
	if err == nil {
		err = j.ctx.Err()
	}
	if err == nil && b.m.ReusePrefix {
		b.clock++
		c.stamp = b.clock
		c.prefix = append(j.prompt, j.result.IDs[:len(j.result.IDs)-1]...)
		c.job = nil
	} else {
		*c = cacheSlot{}
		err = errors.Join(err, b.gpu.ReleaseSequence(i))
	}
	j.err = err
	j.result.Text = j.text.String()
	close(j.pieces)
}

func (b *Batcher) publish(i, id int) {
	j := b.slots[i].job
	r := &j.result
	if len(r.IDs) == 0 {
		j.first = time.Now()
		r.First = j.first.Sub(j.start)
		r.Prefill = r.First
	} else {
		r.Decode = time.Since(j.first)
	}
	r.IDs = append(r.IDs, id)
	piece := b.m.Decode([]int{id})
	j.text.WriteString(piece)
	r.Stopped = id == 248044 || id == 248046
	if !r.Stopped {
		j.pieces <- piece
	}
	if r.Stopped || len(r.IDs) == j.limit {
		b.finish(i, nil)
	}
}

func (b *Batcher) run() {
	defer close(b.done)
	defer func() {
		for i := range b.slots {
			b.gpu.ReleaseSequence(i)
		}
	}()
	for {
		active := 0
		for i := range b.slots {
			if b.slots[i].job != nil {
				active++
			}
		}
		select {
		case <-b.stop:
			return
		default:
		}
		if active == 0 {
			select {
			case <-b.stop:
				return
			case j := <-b.queue:
				b.admit(j)
			}
			active++
		}
	drain:
		for ; active < len(b.slots); active++ {
			select {
			case j := <-b.queue:
				b.admit(j)
			default:
				break drain
			}
		}
		b.tick()
	}
}

// 每轮允许新请求加入，长输入每次最多消耗一个预填充块。
func (b *Batcher) tick() {
	var slots []int
	for i, c := range b.slots {
		j := c.job
		if j == nil {
			continue
		}
		if err := j.ctx.Err(); err != nil {
			b.finish(i, err)
			continue
		}
		if len(j.result.IDs) > 0 {
			slots = append(slots, i)
			continue
		}
		if err := b.gpu.UseSequences([]int{i}, []int{c.s.pos}); err != nil {
			b.finish(i, err)
			continue
		}
		tail := j.prompt[c.s.pos:]
		if len(tail) > compute.MaxPrefillBatch {
			c.s.consume(tail[:compute.MaxPrefillBatch])
			if c.s.err != nil {
				b.finish(i, c.s.err)
			}
			continue
		}
		x := c.s.prefill(tail)
		if c.s.err != nil {
			b.finish(i, c.s.err)
			continue
		}
		id, err := b.m.gpu.Greedy(b.m.matrix("output"), x)
		if err != nil {
			b.finish(i, err)
			continue
		}
		b.publish(i, id)
	}
	if len(slots) == 0 {
		return
	}
	ids, err := b.decode(slots)
	for k, i := range slots {
		if err != nil {
			b.finish(i, err)
		} else {
			b.publish(i, ids[k])
		}
	}
}

func (b *Batcher) decode(slots []int) ([]int, error) {
	peers := make([]*session, len(slots))
	positions := make([]int, len(slots))
	tokens := make([]int, len(slots))
	for j, i := range slots {
		c := &b.slots[i]
		peers[j], positions[j] = c.s, c.s.pos
		ids := c.job.result.IDs
		tokens[j] = ids[len(ids)-1]
	}
	if err := b.gpu.UseSequences(slots, positions); err != nil {
		return nil, err
	}
	if len(slots) == 1 {
		s := peers[0]
		x := s.hidden(tokens[0])
		if s.err != nil {
			return nil, s.err
		}
		id, err := s.gpu.Greedy(s.matrix("output"), x)
		return []int{id}, err
	}
	// 临时会话只组织矩阵行。绝对位置、卷积和注意力历史来自各行自己的会话。
	s := &session{Model: b.m, peers: peers, pos: 1}
	s.trunk(tokens...)
	if s.err != nil {
		return nil, s.err
	}
	heads := make(vector, 0, len(slots)*width)
	for i, peer := range peers {
		peer.pos++
		x, _ := s.mix("output_hc", s.rows[i*wide:(i+1)*wide])
		if s.err != nil {
			return nil, s.err
		}
		heads = append(heads, x...)
	}
	return b.gpu.GreedyBatch(s.matrix("output"), heads)
}
