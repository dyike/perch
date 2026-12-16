// Package compute defines the operations needed by Perch's models.
package compute

type Backend interface {
	// MatVec computes dst = matrix * vector. The matrix is row-major
	// with len(dst) rows and len(vector) columns.
	MatVec(dst, matrix, vector []float32) error
}

// Device owns resources for one loaded model. Prepare marks matrices as
// immutable until Close. Callers pass the same slices to MatVec. Other
// matrices may change between calls. MatVec is synchronous.
type Device interface {
	Backend
	Prepare(matrices ...[]float32) error
	Close() error
}
