// Package cpu provides a reference implementation of tensor operations.
package cpu

type Backend struct{}

func (Backend) MatVec(dst, matrix, vector []float32) {
	for i := range dst {
		var sum float32
		row := matrix[i*len(vector) : (i+1)*len(vector)]
		for j, x := range vector {
			sum += row[j] * x
		}
		dst[i] = sum
	}
}
