package main

import (
	"bytes"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestConfigOverrides(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("PERCH_INVOKE_DIR", dir)
	t.Setenv("PERCH_QWEN4_DIR", "env")
	data := `[common]
tokens=100
dir="ignored"
context=512
ssd-cache="cache"
[run]
tokens=50
gdn-fma=false
[serve]
addr="localhost:8888"
`
	if err := os.WriteFile(filepath.Join(dir, "settings.toml"), []byte(data), 0600); err != nil {
		t.Fatal(err)
	}
	for _, cmd := range []string{"run", "serve"} {
		f := flag.NewFlagSet(cmd, flag.ContinueOnError)
		server := flag.NewFlagSet("serve", flag.ContinueOnError)
		addr := server.String("addr", "", "")
		if cmd == "serve" {
			f.Var(server.Lookup("addr").Value, "addr", "")
		}
		tokens := f.Int("tokens", 0, "")
		f.IntVar(tokens, "n", 0, "")
		context := f.Int("context", 0, "")
		f.IntVar(context, "c", 0, "")
		path := f.String("dir", "env", "")
		cache := f.String("ssd-cache", "", "")
		fma := f.Bool("gdn-fma", true, "")
		f.String("prompt", "private", "")
		args := []string{"-c", "1024"}
		if cmd == "serve" {
			args = append(args, "-n", "7")
		}
		if err := f.Parse(args); err != nil {
			t.Fatal(err)
		}
		if err := applyConfig(f, server, cmd, "settings.toml"); err != nil {
			t.Fatal(err)
		}
		if *context != 1024 || *path != "env" || *cache != filepath.Join(dir, "cache") {
			t.Fatal("path or alias precedence")
		}
		if cmd == "run" && (*tokens != 50 || *fma || *addr != "") {
			t.Fatal("run overrides")
		}
		if cmd == "serve" && (*tokens != 7 || !*fma || *addr != "localhost:8888") {
			t.Fatal("serve overrides")
		}
		var out bytes.Buffer
		if err := printConfig(&out, f, cmd); err != nil {
			t.Fatal(err)
		}
		if strings.Contains(out.String(), "private") || !strings.Contains(out.String(), "context = 1024") {
			t.Fatal(out.String())
		}
	}
}

func TestInvalidConfig(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bad.toml")
	f := flag.NewFlagSet("run", flag.ContinueOnError)
	server := flag.NewFlagSet("serve", flag.ContinueOnError)
	server.String("addr", "", "")
	f.Bool("mtp", true, "")
	f.String("prompt", "", "")
	for _, data := range []string{"[other]", "[serve]\nmpt=true", "[common]\nmtp='false'", "[run]\naddr='localhost'", "[run]\nprompt='text'", "[common]\nmtp=true\nmtp=false"} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		if err := applyConfig(f, server, "run", path); err == nil {
			t.Errorf("accepted %q", data)
		}
	}
	if err := applyConfig(f, server, "run", "none"); err != nil {
		t.Fatal(err)
	}
}
