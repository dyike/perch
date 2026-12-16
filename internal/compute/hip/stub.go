//go:build !hip || !linux || !amd64

package hip

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
)

func New() (compute.Device, error) {
	return nil, fmt.Errorf("HIP backend unavailable in this build; use ./scripts/hip-go run ./cmd/perch run -backend hip ...")
}
