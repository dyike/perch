//go:build hip && linux && amd64

package device

import "testing"

func TestHIPProjections(t *testing.T) { testProjections(t, "hip") }
