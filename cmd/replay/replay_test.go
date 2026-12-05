package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"maps"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/sHyanorn/bidding-lab/pacing"
)

// The Go job of CI runs `uv sync --locked` first: the environment holds the onnxruntime wheel,
// and so the library, and the Python that writes the files these tests read.
var root = filepath.Join("..", "..")

func venv(t *testing.T, path ...string) string {
	t.Helper()
	p := filepath.Join(append([]string{root, ".venv"}, path...)...)
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("%v: run uv sync --locked first", err)
	}
	return p
}

func library(t *testing.T) string {
	return venv(t, "lib", "python3.14", "site-packages", "onnxruntime", "capi", "libonnxruntime.so.1.31.1")
}

// python runs a script with the environment's Python, isolated from the working directory.
func python(t *testing.T, script string, args ...string) {
	t.Helper()
	cmd := exec.Command(venv(t, "bin", "python"), append([]string{"-I", "-c", script}, args...)...)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("python: %v\n%s", err, out)
	}
}

func TestVersionChecksRefuseOtherVersions(t *testing.T) {
	if checkGo(goVersion) != nil || checkGo("go1.27.3") == nil || checkGo("go1.28.0") == nil {
		t.Error("checkGo")
	}
	if checkORT(ortVersion) != nil || checkORT("1.31.0") == nil || checkORT("1.32.0") == nil {
		t.Error("checkORT")
	}
	build := func(version string, replace *debug.Module, amd64 string) *debug.BuildInfo {
		info := &debug.BuildInfo{Deps: []*debug.Module{{Path: ortModule, Version: version, Replace: replace}}}
		if amd64 != "" {
			info.Settings = []debug.BuildSetting{{Key: "GOAMD64", Value: amd64}}
		}
		return info
	}
	if err := checkBuild(build(ortModuleVersion, nil, "v1"), true); err != nil {
		t.Error(err)
	}
	for name, info := range map[string]*debug.BuildInfo{
		"older module":    build("v1.37.0", nil, "v1"),
		"replaced module": build(ortModuleVersion, &debug.Module{Path: "../fork", Version: ""}, "v1"),
		"GOAMD64=v3":      build(ortModuleVersion, nil, "v3"),
		"no GOAMD64":      build(ortModuleVersion, nil, ""),
		"no module":       {Settings: []debug.BuildSetting{{Key: "GOAMD64", Value: "v1"}}},
	} {
		if checkBuild(info, true) == nil {
			t.Errorf("checkBuild accepted a build with %s", name)
		}
	}
	if checkBuild(nil, false) == nil {
		t.Error("checkBuild accepted a binary without build information")
	}
	other := filepath.Join(t.TempDir(), "libonnxruntime.so.1.31.1")
	if err := os.WriteFile(other, make([]byte, libraryBytes), 0o644); err != nil {
		t.Fatal(err)
	}
	if checkLibrary(other) == nil || checkLibrary(other+".missing") == nil {
		t.Error("checkLibrary accepted another file")
	}
}

// TestVersionsOfThisBuild runs every check on the test binary and the environment's library.
func TestVersionsOfThisBuild(t *testing.T) {
	v, err := checkVersions(library(t))
	if err != nil {
		t.Fatal(err)
	}
	if v.Onnxruntime != "1.31.1" || v.LibrarySHA256 != librarySHA256 {
		t.Errorf("versions %+v", v)
	}
}

// TestVersionsModePrintsOneLine: the mode the main read runs before its entry (D080) prints the
// checked versions as one JSON line, and refuses another library file without printing.
func TestVersionsModePrintsOneLine(t *testing.T) {
	var out bytes.Buffer
	if err := versionsMode([]string{"--library", library(t)}, &out); err != nil {
		t.Fatal(err)
	}
	var printed map[string]string
	if err := json.Unmarshal(out.Bytes(), &printed); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"go": goVersion, "onnxruntime_go": ortModuleVersion,
		"onnxruntime": ortVersion, "library_sha256": librarySHA256, "vcs_revision": "",
		"vcs_modified": ""} // a test binary records no VCS settings
	if !maps.Equal(printed, want) || strings.Count(out.String(), "\n") != 1 {
		t.Errorf("printed %q", out.String())
	}
	other := filepath.Join(t.TempDir(), "libonnxruntime.so.1.31.1")
	if err := os.WriteFile(other, make([]byte, libraryBytes), 0o644); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	if versionsMode([]string{"--library", other}, &out) == nil || out.Len() != 0 {
		t.Errorf("another library: printed %q", out.String())
	}
	if versionsMode(nil, &out) == nil {
		t.Error("accepted no --library")
	}
}

// TestBuildVCS reads the revision and the modified flag that go build records (D092).
func TestBuildVCS(t *testing.T) {
	info := &debug.BuildInfo{Settings: []debug.BuildSetting{
		{Key: "GOAMD64", Value: "v1"}, {Key: "vcs.revision", Value: "abc123"},
		{Key: "vcs.modified", Value: "true"},
	}}
	if r, m := buildVCS(info); r != "abc123" || m != "true" {
		t.Errorf("buildVCS: %q %q", r, m)
	}
	if r, m := buildVCS(&debug.BuildInfo{}); r != "" || m != "" {
		t.Errorf("no settings: %q %q", r, m)
	}
	if r, m := buildVCS(nil); r != "" || m != "" {
		t.Errorf("no build information: %q %q", r, m)
	}
}

// writer is the Python table writer of D057 in a few lines: header.json as json.dumps(indent=2)
// with a newline, one little-endian file per column.
const writer = `
import hashlib, json, pathlib
import numpy as np

def write(directory, kind, columns, meta):
    d = pathlib.Path(directory)
    d.mkdir()
    entries = []
    for name, a in columns:
        raw = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<")).tobytes()
        (d / f"{name}.bin").write_bytes(raw)
        entries.append({"name": name, "dtype": a.dtype.name, "shape": list(a.shape),
                        "file": f"{name}.bin", "bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest()})
    header = {"format": "bidding-lab table 1", "kind": kind, "columns": entries, "meta": meta}
    (d / "header.json").write_text(json.dumps(header, indent=2) + "\n")
`

func TestReadsRowsTablePythonWrote(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "rows")
	python(t, writer+`
import sys
x = (np.arange(33, dtype=np.int64) << 33).reshape(3, 11)
write(sys.argv[1], "rows", [
    ("x", x),
    ("timestamp", np.array([0, 86399, 2**40], dtype=np.int64)),
    ("campaign", np.array([7, -1, 2**63 - 1], dtype=np.int64)),
    ("cost", np.array([0.1, -0.0, 5e-324])),
    ("cpo", np.array([1.0, 2.5, 1.7976931348623157e308])),
    ("y", np.array([0, 1, -128], dtype=np.int8)),
], {"days": [0]})
`, dir)
	rows, err := pacing.ReadRows(dir)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]int64, 33)
	for i := range x {
		x[i] = int64(i) << 33
	}
	if !slices.Equal(rows.X, x) || !slices.Equal(rows.Timestamp, []int64{0, 86399, 1 << 40}) ||
		!slices.Equal(rows.Campaign, []int64{7, -1, math.MaxInt64}) || !slices.Equal(rows.Y, []int8{0, 1, -128}) {
		t.Errorf("integers: %v %v %v %v", rows.X, rows.Timestamp, rows.Campaign, rows.Y)
	}
	bits := func(v []float64) []uint64 {
		out := make([]uint64, len(v))
		for i, f := range v {
			out[i] = math.Float64bits(f)
		}
		return out
	}
	if !slices.Equal(bits(rows.Cost), bits([]float64{0.1, math.Copysign(0, -1), math.SmallestNonzeroFloat64})) ||
		!slices.Equal(bits(rows.Cpo), bits([]float64{1, 2.5, math.MaxFloat64})) {
		t.Errorf("floats: %v %v", rows.Cost, rows.Cpo)
	}
}

// TestScoresEqualPythonOnnxRuntime scores a small graph of Gemm-like layers in Python and in Go,
// both with D055's session and batches, over 40,000 rows (two full batches and one of 7,232).
func TestScoresEqualPythonOnnxRuntime(t *testing.T) {
	if _, err := checkVersions(library(t)); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	const n = 40000
	python(t, `
import pathlib, sys
import numpy as np, onnx, onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
out, n = pathlib.Path(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(20261205)
init = [numpy_helper.from_array(np.array(0.01, np.float32), "scale"),
        numpy_helper.from_array(rng.normal(size=(11, 8)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.normal(size=(8, 1)).astype(np.float32), "w2"),
        numpy_helper.from_array(np.array([1], np.int64), "axes")]
nodes = [helper.make_node("Cast", ["x"], ["xf"], to=TensorProto.FLOAT),
         helper.make_node("Mul", ["xf", "scale"], ["xs"]),
         helper.make_node("MatMul", ["xs", "w1"], ["h"]),
         helper.make_node("Relu", ["h"], ["hr"]),
         helper.make_node("MatMul", ["hr", "w2"], ["z2"]),
         helper.make_node("Squeeze", ["z2", "axes"], ["z"]),
         helper.make_node("Sigmoid", ["z"], ["p"]),
         helper.make_node("Mul", ["p", "p"], ["q"])]
graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.INT64, ["n", 11])],
                          [helper.make_tensor_value_info("p", TensorProto.FLOAT, ["n"]),
                           helper.make_tensor_value_info("q", TensorProto.FLOAT, ["n"])], init)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
model.ir_version = 8
onnx.checker.check_model(model)
onnx.save(model, str(out / "graph.onnx"))
x = rng.integers(0, 1000, size=(n, 11), dtype=np.int64)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session = ort.InferenceSession(str(out / "graph.onnx"), options, providers=["CPUExecutionProvider"])
parts = [session.run(None, {"x": x[i:i + 16384]}) for i in range(0, n, 16384)]
(out / "x.bin").write_bytes(x.astype("<i8").tobytes())
for j, name in enumerate(["p", "q"]):
    (out / f"{name}.bin").write_bytes(np.concatenate([p[j] for p in parts]).astype("<f4").tobytes())
`, dir, strconv.Itoa(n))
	read := func(name string) []byte {
		raw, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return raw
	}
	x := make([]int64, n*pacing.Fields)
	if _, err := binary.Decode(read("x.bin"), binary.LittleEndian, x); err != nil {
		t.Fatal(err)
	}
	zeros, floats, small := make([]int64, n), make([]float64, n), make([]int8, n)
	if _, err := pacing.WriteTable(filepath.Join(dir, "rows"), "rows", []pacing.OutColumn{
		{Name: "x", Shape: []int64{n, pacing.Fields}, Data: x},
		{Name: "timestamp", Shape: []int64{n}, Data: zeros},
		{Name: "campaign", Shape: []int64{n}, Data: zeros},
		{Name: "cost", Shape: []int64{n}, Data: floats},
		{Name: "cpo", Shape: []int64{n}, Data: floats},
		{Name: "y", Shape: []int64{n}, Data: small},
	}, map[string]any{"days": []int{0}}); err != nil {
		t.Fatal(err)
	}
	graph := filepath.Join(dir, "graph.onnx")
	graphSHA := sha256Hex(read("graph.onnx"))
	exports := func(name, sha string) string {
		path := filepath.Join(t.TempDir(), "exports.json")
		record := map[string]any{"graphs": []any{map[string]any{"outputs": []string{"p", "q"},
			"float32": map[string]any{"file": name, "sha256": sha}, "int8": map[string]any{"error": "none"}}}}
		raw, err := json.Marshal(record)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}
	args := func(exports, out string) []string {
		return []string{"--library", library(t), "--exports", exports, "--rows", filepath.Join(dir, "rows"),
			"--graph", graph, "--out", filepath.Join(dir, out)}
	}
	for name, a := range map[string][]string{
		"another SHA-256":       args(exports("graph.onnx", strings.Repeat("0", 64)), "a"),
		"a graph not of record": args(exports("other.onnx", graphSHA), "b"),
	} {
		if scoreMode(a) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if err := scoreMode(args(exports("graph.onnx", graphSHA), "scores")); err != nil {
		t.Fatal(err)
	}
	table, err := pacing.ReadTable(filepath.Join(dir, "scores"), "scores")
	if err != nil {
		t.Fatal(err)
	}
	if table.Header.Meta["graph_sha256"] != graphSHA || table.Header.Meta["scorer"] != "go" {
		t.Errorf("meta %v", table.Header.Meta)
	}
	for _, name := range []string{"p", "q"} {
		want := make([]float32, n)
		if _, err := binary.Decode(read(name+".bin"), binary.LittleEndian, want); err != nil {
			t.Fatal(err)
		}
		got, err := pacing.Values[float32](table, name)
		if err != nil {
			t.Fatal(err)
		}
		differ := 0
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				differ++
			}
		}
		if len(got) != n || differ > 0 {
			t.Errorf("%s: %d values, %d differ from Python's", name, len(got), differ)
		}
	}
}

// synthetic writes a rows table of one in-scope campaign-day and one out of scope, plan tables of
// plan days 0 to 18 and 0 to 21, and scores tables of the rows: CTR-DeepFM's, CVR-DeepFM's, LR's.
func synthetic(t *testing.T, dir string) (rows *pacing.RowsTable, plan *pacing.Plan, ctr, cvr []float32) {
	t.Helper()
	const n = 260
	ts := make([]int64, n)
	campaign := make([]int64, n)
	cost := make([]float64, n)
	cpo := make([]float64, n)
	y := make([]int8, n)
	ctr = make([]float32, n)
	cvr = make([]float32, n)
	for i := range n {
		ts[i] = 19*86400 + int64(i*331%86400)
		campaign[i] = 3
		if i >= 250 {
			campaign[i] = 4
		}
		cost[i] = float64(i%7) * 0.125
		cpo[i] = float64(i%11) * 2
		y[i] = int8(i % 3 % 2)
		ctr[i] = float32(i%5+1) / 8
		cvr[i] = float32(i%3+1) / 4
	}
	check := func(_ string, err error) {
		if err != nil {
			t.Fatal(err)
		}
	}
	check(pacing.WriteTable(filepath.Join(dir, "rows"), "rows", []pacing.OutColumn{
		{Name: "x", Shape: []int64{n, pacing.Fields}, Data: make([]int64, n*pacing.Fields)},
		{Name: "timestamp", Shape: []int64{n}, Data: ts},
		{Name: "campaign", Shape: []int64{n}, Data: campaign},
		{Name: "cost", Shape: []int64{n}, Data: cost},
		{Name: "cpo", Shape: []int64{n}, Data: cpo},
		{Name: "y", Shape: []int64{n}, Data: y},
	}, map[string]any{"days": []int{19}}))
	rows, err := pacing.ReadRows(filepath.Join(dir, "rows"))
	if err != nil {
		t.Fatal(err)
	}
	share := make([]float64, 24)
	cumulative := make([]float64, 24)
	for h := range share {
		share[h] = 1.0 / 24
		cumulative[h] = float64(h+1) / 24
	}
	for name, days := range map[string][]int{"plan": {0, 18}, "plan21": {0, 21}} {
		check(pacing.WriteTable(filepath.Join(dir, name), "plan", []pacing.OutColumn{
			{Name: "campaign", Shape: []int64{1}, Data: []int64{3}},
			{Name: "w", Shape: []int64{1, 24}, Data: share},
			{Name: "W", Shape: []int64{1, 24}, Data: cumulative},
			{Name: "default_w", Shape: []int64{24}, Data: share},
			{Name: "default_W", Shape: []int64{24}, Data: cumulative},
		}, map[string]any{"plan_days": days, "slices": 24}))
	}
	if plan, err = pacing.NewPlan([]int64{3}, share, cumulative, share, cumulative); err != nil {
		t.Fatal(err)
	}
	for name, s := range map[string]struct {
		graph string
		p     []float32
	}{
		"ctr":       {"final-ctr-deepfm-37-seed0.onnx", ctr},
		"cvr":       {"final-cvr-deepfm-64-seed0.onnx", cvr},
		"lr-scores": {"trial-lr-1.onnx", ctr},
	} {
		check(pacing.WriteTable(filepath.Join(dir, name), "scores", []pacing.OutColumn{{Name: "p", Shape: []int64{n}, Data: s.p}},
			map[string]any{"rows": rows.Table.SHA256, "graph": s.graph}))
	}
	return rows, plan, ctr, cvr
}

func TestRunWritesTheReplayOfPacing(t *testing.T) {
	dir := t.TempDir()
	rows, plan, ctr, cvr := synthetic(t, dir)
	config, err := pacing.ReadConfig(filepath.Join(root, "config", "pacing.json"))
	if err != nil {
		t.Fatal(err)
	}
	commit := strings.Repeat("a", 40)
	args := func(out string, extra ...string) []string {
		return append([]string{"--library", library(t), "--rows", filepath.Join(dir, "rows"),
			"--scores", filepath.Join(dir, "ctr"), "--scores", filepath.Join(dir, "cvr"),
			"--plan", filepath.Join(dir, "plan"), "--config", filepath.Join(root, "config", "pacing.json"),
			"--pacer", "pid", "--index", "7", "--r", "0.5", "--model", "prod", "--seed", "0",
			"--commit", commit, "--out", filepath.Join(dir, out), "--record", filepath.Join(dir, out+".json")}, extra...)
	}
	if err := runMode(args("replay")); err != nil {
		t.Fatal(err)
	}

	prod := make([]float64, len(ctr))
	for i := range ctr {
		prod[i] = float64(float32(ctr[i] * cvr[i]))
	}
	pacer, err := config.Pacer(pacing.PID, 7)
	if err != nil {
		t.Fatal(err)
	}
	s := pacing.Settings{R: 0.5, YBar: config.YBar, PhiLow: config.PhiLow, MuHigh: config.MuHigh, MinRows: pacing.MinRows}
	days, totals, err := pacing.Run(rows.Rows, prod, plan, pacer, s)
	if err != nil {
		t.Fatal(err)
	}
	if len(days) != 1 || days[0].Campaign != 3 || totals.Wins == 0 || totals.Wins == days[0].Rows {
		t.Fatalf("the synthetic rows test nothing: %+v", totals)
	}
	raw, err := os.ReadFile(filepath.Join(dir, "replay.json"))
	if err != nil {
		t.Fatal(err)
	}
	var record struct {
		Utility, Value, Spend float64
		Wins, Binding         int64
		CampaignDays          int64    `json:"campaign_days"`
		Replay                string   `json:"replay_sha256"`
		Rows                  string   `json:"rows_sha256"`
		Config                string   `json:"config_sha256"`
		Scores                []string `json:"scores_sha256"`
		Commit, Pacer, Model  string
		Versions              versions
		Index, Slices         int
		Seed                  *int
		R                     float64
	}
	if err := json.Unmarshal(raw, &record); err != nil {
		t.Fatal(err)
	}
	if record.Utility != totals.Utility || record.Value != totals.Value || record.Spend != totals.Spend ||
		record.Wins != totals.Wins || record.CampaignDays != 1 || record.Binding != totals.Binding {
		t.Errorf("record %+v, totals %+v", record, totals)
	}
	table, err := pacing.ReadTable(filepath.Join(dir, "replay"), "replay")
	if err != nil {
		t.Fatal(err)
	}
	if record.Replay != table.SHA256 || record.Rows != rows.Table.SHA256 || record.Config != config.SHA256 ||
		len(record.Scores) != 2 || record.Pacer != "pid" || record.Index != 7 || record.Slices != 24 ||
		record.Commit != commit || record.Versions.Onnxruntime != ortVersion || record.Seed == nil || *record.Seed != 0 {
		t.Errorf("record %+v", record)
	}
	phi, err := pacing.Values[float64](table, "phi")
	if err != nil || !slices.Equal(phi, days[0].Phi) {
		t.Errorf("phi %v, expected %v (%v)", phi, days[0].Phi, err)
	}
	meta := table.Header.Meta
	if meta["replayer"] != "go" || meta["seed"] != 0.0 || meta["rows_sha256"] != rows.Table.SHA256 ||
		meta["totals"].(map[string]any)["wins"] != float64(totals.Wins) {
		t.Errorf("replay meta %v", meta)
	}

	// LR has one fit and no seed.
	lr := slices.Delete(args("lr", "--model", "lr", "--seed", ""), 6, 8) // PROD's second --scores
	lr[5] = filepath.Join(dir, "lr-scores")
	if err := runMode(lr); err != nil {
		t.Fatal(err)
	}
	lrTable, err := pacing.ReadTable(filepath.Join(dir, "lr"), "replay")
	if err != nil || lrTable.Header.Meta["seed"] != nil {
		t.Errorf("LR replay: seed %v (%v)", lrTable.Header.Meta["seed"], err)
	}

	swapped := args("k")
	swapped[5], swapped[7] = swapped[7], swapped[5]
	lrWithProd := args("m", "--model", "lr", "--seed", "")
	lrWithProd[5] = filepath.Join(dir, "lr-scores")
	refused := map[string][]string{
		"r 0.3":                 args("a", "--r", "0.3"),
		"short commit":          args("b", "--commit", "abc"),
		"none index 1":          args("c", "--pacer", "none", "--index", "1"),
		"pid index 24":          args("d", "--index", "24"),
		"upper-case model":      args("e", "--model", "PROD"),
		"esmm with two tables":  args("g", "--model", "esmm"),
		"esmm with ctr's table": slices.Delete(args("o", "--model", "esmm"), 6, 8),
		"prod of seed 1":        args("h", "--seed", "1"),
		"prod without a seed":   args("i", "--seed", ""),
		"lr with a seed":        slices.Delete(args("j", "--model", "lr"), 6, 8),
		"cvr before ctr":        swapped,
		"lr with two tables":    lrWithProd,
		"plan of days 0 to 21":  args("n", "--plan", filepath.Join(dir, "plan21")),
		"record exists":         args("replay"),
	}
	if err := os.Rename(filepath.Join(dir, "ctr"), filepath.Join(dir, "ctr-moved")); err != nil {
		t.Fatal(err)
	}
	refused["missing scores"] = args("f")
	for name, a := range refused {
		if runMode(a) == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

func TestScoresFromAnotherRowsTableAreRefused(t *testing.T) {
	dir := t.TempDir()
	rows, _, ctr, _ := synthetic(t, dir)
	other := filepath.Join(dir, "other")
	if _, err := pacing.WriteTable(other, "scores", []pacing.OutColumn{{Name: "p", Shape: []int64{int64(len(ctr))}, Data: ctr}},
		map[string]any{"rows": strings.Repeat("0", 64)}); err != nil {
		t.Fatal(err)
	}
	every := []*regexp.Regexp{regexp.MustCompile(`.*`)}
	if _, _, err := readScores([]string{other}, every, "p", rows.Table.SHA256, len(ctr)); err == nil {
		t.Error("accepted scores of another rows table")
	}
	if _, _, err := readScores([]string{filepath.Join(dir, "ctr")}, every, "p", rows.Table.SHA256, len(ctr)+1); err == nil {
		t.Error("accepted scores of another length")
	}
}
