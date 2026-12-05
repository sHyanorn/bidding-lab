package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// bidders are the models of H3 to H5 with the scores tables each bids from (D051, D072).
var bidders = []struct {
	model, seed string
	scores      []string
}{
	{"lr", "", []string{"trial-lr-1"}},
	{"prod", "0", []string{"final-ctr-deepfm-37-seed0", "final-cvr-deepfm-64-seed0"}},
	{"esmm", "0", []string{"final-esmm-38-seed0"}},
}

// TestSyntheticRun is the end-to-end run of SPEC 5 and D058. Python writes synthetic rows of
// days 0 to 21, the validation rows table, the plan tables, small CTR-DeepFM, CVR-DeepFM, ESMM
// and LR graphs (float32 and int8) and their scores of record. Go scores every graph, and
// `scores-check` must find Go's scores equal to Python's bit for bit. Go's `run` and the Python
// reference then replay LR, PROD and ESMM on Go's scores for none and the 48 configurations,
// both r, at 24 and 96 slices; `replay-check` must find every run identical (D053), and
// `pacing-trials` writes the tuning lines from Go's records.
func TestSyntheticRun(t *testing.T) {
	lib := library(t)
	if _, err := checkVersions(lib); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	config, err := filepath.Abs(filepath.Join(root, "config", "pacing.json"))
	if err != nil {
		t.Fatal(err)
	}
	python(t, `
import pathlib, sys
from bidding_lab import synthetic
synthetic.serving_run(pathlib.Path(sys.argv[1]))
`, dir)
	for _, sub := range []string{"scores-go", "replays", "runs"} {
		if err := os.Mkdir(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	exports := filepath.Join(dir, "repo", "records", "exports.json")
	rows := filepath.Join(dir, "rows")

	files := graphsOfRecord(t, exports)
	if len(files) != 8 {
		t.Fatalf("graphs %v: expected 4 float32 and 4 int8", files)
	}
	for _, file := range files {
		if err := scoreMode([]string{"--library", lib, "--exports", exports, "--rows", rows,
			"--graph", filepath.Join(dir, "graphs", file),
			"--out", filepath.Join(dir, "scores-go", strings.TrimSuffix(file, ".onnx"))}); err != nil {
			t.Fatal(err)
		}
	}
	python(t, `
import pathlib, sys
from bidding_lab import compare
from bidding_lab.versions import installed_versions
d = pathlib.Path(sys.argv[1])
compare.scores_check(d / "repo", d / "scores-python", d / "scores-go", installed_versions(), "0" * 40)
`, dir)
	var record struct {
		GoPython struct {
			Equal  bool             `json:"equal"`
			Graphs []map[string]any `json:"graphs"`
		} `json:"go_python"`
	}
	readJSON(t, exports, &record)
	if !record.GoPython.Equal || len(record.GoPython.Graphs) != len(files) {
		t.Fatalf("Go's scores against Python's: %+v", record.GoPython)
	}

	commit := strings.Repeat("c", 40)
	runs := 0
	for _, b := range bidders {
		for _, slices := range []int{24, 96} {
			for _, r := range []string{"0.25", "0.5"} {
				for _, pacer := range []struct {
					name    string
					indices int
				}{{"none", 1}, {"pid", 24}, {"dual", 24}} {
					for i := range pacer.indices {
						name := runName(b.model, b.seed, r, pacer.name, i, slices)
						args := []string{"--library", lib, "--rows", rows}
						for _, s := range b.scores {
							args = append(args, "--scores", filepath.Join(dir, "scores-go", s))
						}
						args = append(args, "--plan", filepath.Join(dir, fmt.Sprintf("plan-days-00-18-slices-%d", slices)),
							"--config", config, "--pacer", pacer.name, "--index", strconv.Itoa(i), "--r", r,
							"--model", b.model, "--seed", b.seed, "--commit", commit,
							"--out", filepath.Join(dir, "replays", name), "--record", filepath.Join(dir, "runs", name+".json"))
						if err := runMode(args); err != nil {
							t.Fatalf("%s: %v", name, err)
						}
						runs++
					}
				}
			}
		}
	}

	python(t, `
import pathlib, sys
from bidding_lab import compare, pacing
from bidding_lab.versions import installed_versions
d, config = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
scores = {"lr": ["trial-lr-1"], "prod": ["final-ctr-deepfm-37-seed0", "final-cvr-deepfm-64-seed0"],
          "esmm": ["final-esmm-38-seed0"]}
for model, seed in (("lr", None), ("prod", 0), ("esmm", 0)):
    for slices in pacing.SLICES:
        for r in pacing.R_VALUES:
            for pacer in pacing.PACERS:
                indices = [0] if pacer == pacing.NONE else list(range(pacing.DUAL_STEPS))
                pacing.replay_reference(d / "rows", [d / "scores-go" / s for s in scores[model]], model,
                                        seed, d / pacing.plan_name((0, 18), slices), config, pacer,
                                        indices, r, d / "replays")
compare.replay_check(d / "replays", d / "repo" / compare.REPLAY_CHECK, installed_versions(), "0" * 40)
compare.pacing_trials(d / "repo", d / "runs", d / "repo" / compare.REPLAY_CHECK)
`, dir, config)
	var check struct {
		Compared      int  `json:"compared"`
		AllIdentical  bool `json:"all_identical"`
		MultiplierULP int  `json:"multiplier_ulp"`
		Runs          []struct {
			Model, Pacer string
			R            float64
			Slices       int
			CampaignDays int      `json:"campaign_days"`
			Differs      []string `json:"differs"`
		} `json:"runs"`
	}
	readJSON(t, filepath.Join(dir, "repo", "records", "replay-check.json"), &check)
	if check.Compared != runs || runs != 3*2*2*49 || !check.AllIdentical {
		for _, r := range check.Runs {
			if len(r.Differs) > 0 {
				t.Errorf("%s %s r %v, %d slices: %v", r.Model, r.Pacer, r.R, r.Slices, r.Differs)
			}
		}
		t.Fatalf("%d runs compared of %d; all identical: %v", check.Compared, runs, check.AllIdentical)
	}
	t.Logf("%d runs identical; multipliers at most %d units in the last place apart", runs, check.MultiplierULP)

	// Budgets bind on some campaign-days and not on others, so the cap and the pacers matter.
	for _, b := range bidders {
		var run struct {
			CampaignDays int `json:"campaign_days"`
			Binding      int `json:"binding"`
		}
		readJSON(t, filepath.Join(dir, "runs", runName(b.model, b.seed, "0.5", "none", 0, 24)+".json"), &run)
		if run.Binding == 0 || run.Binding == run.CampaignDays {
			t.Errorf("%s: %d of %d campaign-days binding at r 0.5", b.model, run.Binding, run.CampaignDays)
		}
	}

	raw, err := os.ReadFile(filepath.Join(dir, "repo", "records", "pacing-trials.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	for i, text := range lines {
		var line struct {
			Slices int    `json:"slices"`
			Commit string `json:"commit"`
		}
		if err := json.Unmarshal([]byte(text), &line); err != nil || line.Slices != 24 || line.Commit != commit {
			t.Fatalf("pacing-trials.jsonl line %d: %s (%v)", i, text, err)
		}
	}
	if len(lines) != 3*2*49 {
		t.Errorf("pacing-trials.jsonl: %d lines, expected %d", len(lines), 3*2*49)
	}
}

// runName names a Go replay table as replay-ref names its own, with -go for -python.
func runName(model, seed, r, pacer string, index, slices int) string {
	if seed != "" {
		seed = "-seed" + seed
	}
	return fmt.Sprintf("replay-%s%s-r%s-%s-%d-s%d-go", model, seed, r, pacer, index, slices)
}

func readJSON(t *testing.T, path string, v any) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		t.Fatalf("%s: %v", path, err)
	}
}

// graphsOfRecord lists the graph files of records/exports.json, float32 and int8.
func graphsOfRecord(t *testing.T, exports string) []string {
	t.Helper()
	var record struct {
		Graphs []struct {
			Float32 struct{ File string } `json:"float32"`
			Int8    struct{ File string } `json:"int8"`
		} `json:"graphs"`
	}
	readJSON(t, exports, &record)
	var files []string
	for _, g := range record.Graphs {
		for _, f := range []string{g.Float32.File, g.Int8.File} {
			if f != "" {
				files = append(files, f)
			}
		}
	}
	return files
}
