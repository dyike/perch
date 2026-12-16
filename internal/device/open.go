// Package device connects platform-specific implementations to the CLI.
package device

import (
	"fmt"

	"github.com/dyike/perch/internal/compute"
	"github.com/dyike/perch/internal/compute/cpu"
	"github.com/dyike/perch/internal/compute/hip"
)

// Open is the only place that selects a hardware implementation.
func Open(name string) (compute.Device, error) {
	switch name {
	case "cpu":
		return cpu.Backend{}, nil
	case "hip":
		return hip.New()
	default:
		return nil, fmt.Errorf("unknown backend %q (available choices: cpu, hip)", name)
	}
}
