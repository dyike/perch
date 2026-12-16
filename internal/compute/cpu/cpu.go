// Package cpu provides a reference implementation of tensor operations.
package cpu

type Backend struct{}

func (Backend) MatVec(dst, matrix, vector []float32) error {
	for i := range dst {
		var sum float32
		row := matrix[i*len(vector) : (i+1)*len(vector)]
		for j, x := range vector {
			sum += row[j] * x
		}
		dst[i] = sum
	}
	return nil
}

// Host weights are already accessible to the CPU.
func (Backend) Prepare(...[]float32) error { return nil }
func (Backend) Close() error               { return nil }
