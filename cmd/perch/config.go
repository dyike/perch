package main

import (
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"

	"github.com/pelletier/go-toml/v2"
)

func configKey(name string) string {
	switch name {
	case "c":
		return "context"
	case "n", "max-tokens":
		return "tokens"
	case "config", "print-config", "prompt":
		return ""
	}
	return name
}

func configPath(base, path string) (string, error) {
	if path == "" || filepath.IsAbs(path) {
		return path, nil
	}
	if path == "~" || strings.HasPrefix(path, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return "", err
		}
		return filepath.Join(home, strings.TrimPrefix(path[1:], "/")), nil
	}
	return filepath.Abs(filepath.Join(base, path))
}

// Parse CLI first so aliases and explicitly supplied false values take precedence.
// Set records file options in Visit too, preserving mode-dependent defaults.
func applyConfig(flags, server *flag.FlagSet, command, path string) error {
	if path == "none" {
		return nil
	}
	optional := path == ""
	if optional {
		path = "perch.toml"
	} else {
		var err error
		path, err = configPath(os.Getenv("PERCH_INVOKE_DIR"), path)
		if err != nil {
			return err
		}
	}
	data, err := os.ReadFile(path)
	if optional && os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	var sections map[string]map[string]any
	if err := toml.Unmarshal(data, &sections); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	for section, values := range sections {
		if section != "common" && section != "run" && section != "serve" {
			return fmt.Errorf("%s: unknown section [%s]", path, section)
		}
		for name, value := range values {
			f := flags.Lookup(name)
			if server.Lookup(name) != nil {
				f = nil
				if section == "serve" {
					f = server.Lookup(name)
				}
			}
			if f == nil || configKey(name) != name {
				return fmt.Errorf("%s: unknown option [%s].%s", path, section, name)
			}
			want := f.Value.(flag.Getter).Get()
			valid := false
			switch want.(type) {
			case int:
				_, valid = value.(int64)
			case bool:
				_, valid = value.(bool)
			case string:
				_, valid = value.(string)
			}
			if !valid {
				return fmt.Errorf("%s: [%s].%s expects %T", path, section, name, want)
			}
		}
	}
	explicit := map[string]bool{"dir": os.Getenv("PERCH_QWEN4_DIR") != ""}
	flags.Visit(func(f *flag.Flag) { explicit[configKey(f.Name)] = true })
	// A legacy command-line preset takes priority over the file's tuning values.
	if explicit["profile"] {
		for _, key := range []string{"mixed-precision", "prefill-batch", "expert-slots"} {
			explicit[key] = true
		}
	}
	for _, section := range []string{"common", command} {
		for name, value := range sections[section] {
			if explicit[name] {
				continue
			}
			s := fmt.Sprint(value)
			switch name {
			case "mmproj", "dir", "dflash-model", "ssd-cache":
				s, err = configPath(filepath.Dir(path), s)
				if err != nil {
					return err
				}
			}
			if err := flags.Set(name, s); err != nil {
				return fmt.Errorf("%s: [%s].%s: %w", path, section, name, err)
			}
		}
	}
	fmt.Fprintln(os.Stderr, "Config ·", path)
	return nil
}

func printConfig(out io.Writer, flags *flag.FlagSet, command string) error {
	values := map[string]any{}
	flags.VisitAll(func(f *flag.Flag) {
		if f.Name != "profile" && configKey(f.Name) == f.Name {
			values[f.Name] = f.Value.(flag.Getter).Get()
		}
	})
	return toml.NewEncoder(out).Encode(map[string]any{command: values})
}
