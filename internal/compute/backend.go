// Package compute defines the operations needed by Perch's models.
package compute

type Backend interface {
	// MatVec computes dst = matrix * vector. The matrix is row-major
	// with len(dst) rows and len(vector) columns.
	MatVec(dst, matrix, vector []float32)
}
