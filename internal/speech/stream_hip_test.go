//go:build hip

package speech

import (
	"encoding/binary"
	"os"
	"testing"
)

func TestSpeechGPU(t *testing.T) {
	dir := os.Getenv("PERCH_TTS_DIR")
	if dir == "" {
		t.Skip("set PERCH_TTS_DIR and run scripts/build-speech")
	}
	t.Chdir("../..")
	g, err := Open(dir, true)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	scores := make([]float32, 151936)
	scores[2049], scores[150000] = 1, 1
	if id := g.bestToken(g.put(scores, len(scores))); id != 2049 {
		t.Fatalf("argmax tie: %d", id)
	}
	frames := make([]codes, 12)
	for i := range frames {
		for j := range frames[i] {
			frames[i][j] = (i*17 + j*67) % 2048
		}
	}
	g.top = 0
	full := g.newVocoder(len(frames)).decode(frames)
	g.top = 0
	v := g.newVocoder(len(frames))
	split := append(v.decode(frames[:1]), v.decode(frames[1:])...)
	if len(full) != len(frames)*samplesPerFrame*2 || len(full) != len(split) {
		t.Fatal("incorrect PCM length")
	}
	peak := 0
	for i := 0; i < len(full); i += 2 {
		a := int(int16(binary.LittleEndian.Uint16(full[i:])))
		b := int(int16(binary.LittleEndian.Uint16(split[i:])))
		peak = max(peak, a-b, b-a)
	}
	if peak > 2 {
		t.Fatalf("PCM differs by %d across chunk sizes", peak)
	}
}
