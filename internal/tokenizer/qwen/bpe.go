package qwen

import "container/heap"

type pair struct{ left, right int }
type merge struct{ rank, id int }
type candidate struct {
	pair
	merge
	pos int
}
type queue []candidate

func (q queue) Len() int { return len(q) }
func (q queue) Less(i, j int) bool {
	if q[i].rank == q[j].rank {
		return q[i].pos < q[j].pos
	}
	return q[i].rank < q[j].rank
}
func (q queue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *queue) Push(x any)   { *q = append(*q, x.(candidate)) }
func (q *queue) Pop() any     { n := len(*q) - 1; v := (*q)[n]; *q = (*q)[:n]; return v }

// BPE 把相邻的两个编号替换成一个新编号。合并表里越靠前的规则优先级越高。
// 用下标模拟双向链表，每次只需更新合并点左右两边的候选。
func (t *Tokenizer) piece(out []int, s string) []int {
	if len(s) == 1 {
		return append(out, t.bytes[s[0]])
	}
	type node struct{ id, prev, next int }
	nodes := make([]node, len(s))
	for i := range len(s) {
		nodes[i] = node{t.bytes[s[i]], i - 1, i + 1}
	}
	var q queue
	offer := func(i int) {
		if i < 0 || nodes[i].next >= len(nodes) {
			return
		}
		p := pair{nodes[i].id, nodes[nodes[i].next].id}
		if m, ok := t.merges[p]; ok {
			heap.Push(&q, candidate{p, m, i})
		}
	}
	for i := range nodes {
		offer(i)
	}
	for len(q) > 0 {
		c := heap.Pop(&q).(candidate)
		left := &nodes[c.pos]
		if left.id != c.left || left.next >= len(nodes) {
			continue
		}
		right := &nodes[left.next]
		if right.id != c.right {
			continue
		} // 邻居已合并，旧候选失效。
		left.id, left.next = c.id, right.next
		right.id = -1
		if left.next < len(nodes) {
			nodes[left.next].prev = c.pos
		}
		offer(left.prev)
		offer(c.pos)
	}
	for i := 0; i < len(nodes); i = nodes[i].next {
		out = append(out, nodes[i].id)
	}
	return out
}
