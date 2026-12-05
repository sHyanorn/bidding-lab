package main

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestPipelineEndToEnd is the end-to-end run of the M5 pipeline on synthetic data (plan M5.3,
// D087): it builds this command as CI builds it, with GOAMD64=v1 (D051, D070), and runs
// tests/test_pipeline_run.py with the binary's path, which every stage that scores or replays
// in Go starts as a process of its own.
func TestPipelineEndToEnd(t *testing.T) {
	bin := filepath.Join(t.TempDir(), "replay")
	build := exec.Command("go", "build", "-o", bin, ".")
	build.Env = append(os.Environ(), "GOAMD64=v1")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build: %v\n%s", err, out)
	}
	// The command runs in the repository's root, so the interpreter's path is made absolute.
	interpreter, err := filepath.Abs(venv(t, "bin", "python"))
	if err != nil {
		t.Fatal(err)
	}
	test := exec.Command(interpreter, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider",
		filepath.Join("tests", "test_pipeline_run.py"))
	test.Dir = root
	test.Env = append(os.Environ(), "BIDDING_LAB_REPLAY="+bin)
	out, err := test.CombinedOutput()
	if err != nil {
		t.Fatalf("pytest: %v\n%s", err, out)
	}
	if text := string(out); !strings.Contains(text, " passed") || strings.Contains(text, "skipped") {
		t.Fatalf("pytest ran no test of the pipeline:\n%s", text)
	}
}
