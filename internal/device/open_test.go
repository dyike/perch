package device

import (
	"slices"
	"testing"
)

// Run the same contract against every enabled platform backend.
func testProjections(t *testing.T, name string) {
	t.Helper()
	d, err := Open(name)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := d.Close(); err != nil {
			t.Error(err)
		}
	})
	a := []float32{1, 2, 3, 4, 5, 6}
	if err := d.Prepare(a, a, a[:4]); err != nil {
		t.Fatal(err)
	}
	check := func(matrix, x, want []float32) {
		t.Helper()
		y := make([]float32, len(want))
		if err := d.MatVec(y, matrix, x); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(y, want) {
			t.Fatalf("got %v want %v", y, want)
		}
	}
	check(a, []float32{1, 0, 1}, []float32{4, 10})
	check(a[:4], []float32{1, 2}, []float32{5, 11})
	check(a, []float32{0, 1, 0}, []float32{2, 5})
	// An unprepared matrix must still reflect edits between calls.
	m := slices.Clone(a)
	check(m, []float32{1, 0, 0}, []float32{1, 4})
	m[0] = 9
	check(m, []float32{1, 0, 0}, []float32{9, 4})
	check(a, []float32{1, 0, 0}, []float32{1, 4})
}

func TestCPUProjections(t *testing.T) { testProjections(t, "cpu") }
func TestUnknownDevice(t *testing.T) {
	if _, err := Open("unknown"); err == nil {
		t.Fatal("unknown device accepted")
	}
}
