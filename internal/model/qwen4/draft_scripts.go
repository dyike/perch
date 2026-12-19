package qwen4

import (
	"math/bits"
	"strings"
	"unicode/utf8"

	"github.com/dyike/perch/internal/compute"
)

// 顺序与 Qwen4 草稿头一致。纯 ASCII 单词属于拉丁组，但不触发扩表。
func scriptBit(c rune) uint16 {
	switch {
	case c >= 0xc0 && c < 0x250 && c != 0xd7 && c != 0xf7 || c >= 0x1e00 && c < 0x1f00:
		return 1
	case c >= 0x370 && c < 0x400 || c >= 0x1f00 && c < 0x2000:
		return 2
	case c >= 0x400 && c < 0x530:
		return 4
	case c >= 0x530 && c < 0x590:
		return 8
	case c >= 0x590 && c < 0x600:
		return 16
	case c >= 0x600 && c < 0x700 || c >= 0x750 && c < 0x780 || c >= 0xfb50 && c < 0xfe00 || c >= 0xfe70 && c < 0xff00:
		return 32
	case c >= 0x900 && c < 0xe00:
		return 64
	case c >= 0xe00 && c < 0xe80:
		return 128
	case c >= 0x10a0 && c < 0x1100:
		return 256
	case c >= 0xac00 && c < 0xd7b0 || c >= 0x1100 && c < 0x1200 || c >= 0x3130 && c < 0x3190:
		return 512
	case c >= 0x3040 && c < 0x3100:
		return 1024
	case c >= 0x4e00 && c < 0xa000 || c >= 0x3400 && c < 0x4dc0 || c >= 0xf900 && c < 0xfb00:
		return 2048
	}
	return 0
}

func draftScript(text string) (trigger, group uint16) {
	text = strings.TrimPrefix(text, " ")
	latin := text != "" && utf8.ValidString(text)
	for _, c := range text {
		bit := scriptBit(c)
		trigger |= bit
		latin = latin && (bit == 1 || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z')
	}
	if latin {
		return trigger, 1
	}
	other := trigger &^ 1
	return trigger, other & -other
}

func (m *Model) draftScripts() *compute.DraftScripts {
	d := &compute.DraftScripts{Trigger: make([]uint16, len(m.tokens)), Group: make([]uint16, len(m.tokens))}
	for id := range m.tokens {
		// 该模型 GGUF 的控制词类型为 3，之后是类型 5 的未使用行。
		if id >= 248044 {
			if id < 248077 {
				d.Special = append(d.Special, float32(id))
			}
			continue
		}
		trigger, group := draftScript(m.Decode([]int{id}))
		d.Trigger[id] = trigger
		if id >= compute.QwenDraftPrefix && group != 0 {
			d.Group[id] = group
			i := bits.TrailingZeros16(group)
			d.IDs[i] = append(d.IDs[i], float32(id))
		}
	}
	return d
}
