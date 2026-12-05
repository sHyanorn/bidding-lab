package pacing

import (
	"encoding/json"
	"go/parser"
	"go/token"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func writeRows(t *testing.T, dir string) string {
	t.Helper()
	x := make([]int64, 3*Fields)
	for i := range x {
		x[i] = int64(i) << 33
	}
	cols := []OutColumn{
		{"x", []int64{3, Fields}, x},
		{"timestamp", []int64{3}, []int64{0, 86399, 86400}},
		{"campaign", []int64{3}, []int64{7, 7, math.MaxInt64}},
		{"cost", []int64{3}, []float64{0.5, math.Copysign(0, -1), math.SmallestNonzeroFloat64}},
		{"cpo", []int64{3}, []float64{1, 2, math.MaxFloat64}},
		{"y", []int64{3}, []int8{0, 1, -1}},
	}
	sha, err := WriteTable(dir, "rows", cols, map[string]any{"days": []int{0, 1}})
	if err != nil {
		t.Fatal(err)
	}
	return sha
}

func TestTablesRoundTrip(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "rows")
	sha := writeRows(t, dir)
	rows, err := ReadRows(dir)
	if err != nil {
		t.Fatal(err)
	}
	if rows.Table.SHA256 != sha {
		t.Errorf("header SHA-256 %s, writer returned %s", rows.Table.SHA256, sha)
	}
	if rows.X[Fields] != int64(Fields)<<33 || rows.Campaign[2] != math.MaxInt64 || rows.Y[2] != -1 {
		t.Errorf("values changed: x %v, campaign %v, y %v", rows.X[:Fields+1], rows.Campaign, rows.Y)
	}
	if math.Float64bits(rows.Cost[1]) != 1<<63 || rows.Cost[2] != math.SmallestNonzeroFloat64 {
		t.Errorf("float64 bits changed: %v", rows.Cost)
	}
	if _, err := os.Stat(dir + ".part"); !os.IsNotExist(err) {
		t.Errorf("%s.part left behind (%v)", dir, err)
	}
	if _, err := WriteTable(dir, "rows", nil, nil); err == nil {
		t.Error("an existing table was written again")
	}
}

// edit rewrites the header of a copy of the rows table.
func edit(t *testing.T, change func(h map[string]any, dir string)) string {
	t.Helper()
	dir := filepath.Join(t.TempDir(), "rows")
	writeRows(t, dir)
	path := filepath.Join(dir, headerFile)
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var h map[string]any
	if err := json.Unmarshal(raw, &h); err != nil {
		t.Fatal(err)
	}
	change(h, dir)
	if raw, err = json.Marshal(h); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func column(h map[string]any, i int) map[string]any {
	return h["columns"].([]any)[i].(map[string]any)
}

func TestReaderRefusesTables(t *testing.T) {
	cases := map[string]func(h map[string]any, dir string){
		"format":         func(h map[string]any, _ string) { h["format"] = "bidding-lab table 2" },
		"kind":           func(h map[string]any, _ string) { h["kind"] = "scores" },
		"unknown key":    func(h map[string]any, _ string) { h["extra"] = 1 },
		"dtype":          func(h map[string]any, _ string) { column(h, 1)["dtype"] = "float64" },
		"unknown dtype":  func(h map[string]any, _ string) { column(h, 1)["dtype"] = "int32" },
		"shape":          func(h map[string]any, _ string) { column(h, 1)["shape"] = []int{2} },
		"bytes":          func(h map[string]any, _ string) { column(h, 1)["bytes"] = 16 },
		"sha256":         func(h map[string]any, _ string) { column(h, 1)["sha256"] = strings.Repeat("0", 64) },
		"file outside":   func(h map[string]any, _ string) { column(h, 1)["file"] = "../timestamp.bin" },
		"file header":    func(h map[string]any, _ string) { column(h, 1)["file"] = headerFile },
		"column twice":   func(h map[string]any, _ string) { column(h, 2)["name"] = "timestamp" },
		"order":          func(h map[string]any, _ string) { c := h["columns"].([]any); c[1], c[2] = c[2], c[1] },
		"missing column": func(h map[string]any, _ string) { h["columns"] = h["columns"].([]any)[:5] },
		"second dim":     func(h map[string]any, _ string) { column(h, 0)["shape"] = []int{Fields, 3} },
		"changed file": func(_ map[string]any, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "cost.bin"), make([]byte, 24), 0o644); err != nil {
				panic(err)
			}
		},
		"short file": func(_ map[string]any, dir string) {
			if err := os.WriteFile(filepath.Join(dir, "y.bin"), []byte{0, 1}, 0o644); err != nil {
				panic(err)
			}
		},
	}
	for name, change := range cases {
		t.Run(name, func(t *testing.T) {
			if _, err := ReadRows(edit(t, change)); err == nil {
				t.Error("refused nothing")
			}
		})
	}
}

func TestReadPlanAndShares(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "plan")
	cols := []OutColumn{
		{"campaign", []int64{2}, []int64{3, 5}},
		{"w", []int64{2, 4}, []float64{1, 2, 3, 4, 5, 6, 7, 8}},
		{"W", []int64{2, 4}, []float64{1, 3, 6, 10, 5, 11, 18, 26}},
		{"default_w", []int64{4}, []float64{0.25, 0.25, 0.25, 0.25}},
		{"default_W", []int64{4}, []float64{0.25, 0.5, 0.75, 1}},
	}
	if _, err := WriteTable(dir, "plan", cols, nil); err != nil {
		t.Fatal(err)
	}
	plan, _, err := ReadPlan(dir)
	if err != nil {
		t.Fatal(err)
	}
	w, W := plan.Shares(5)
	dw, dW := plan.Shares(4)
	if plan.Slices != 4 || !slices.Equal(w, []float64{5, 6, 7, 8}) || !slices.Equal(W, []float64{5, 11, 18, 26}) ||
		!slices.Equal(dw, plan.DefaultShare) || !slices.Equal(dW, plan.DefaultCumulative) {
		t.Errorf("shares of 5: %v %v; of 4: %v %v", w, W, dw, dW)
	}
	if _, err := NewPlan([]int64{5, 3}, make([]float64, 8), make([]float64, 8), make([]float64, 4), make([]float64, 4)); err == nil {
		t.Error("campaigns out of order accepted")
	}
	if _, err := NewPlan(nil, nil, nil, make([]float64, 7), make([]float64, 7)); err == nil {
		t.Error("7 slices accepted, which do not divide the day")
	}
}

func TestReplayTableColumns(t *testing.T) {
	days := []CampaignDay{{Day: 19, Campaign: 4, Rows: 200, Wins: 1, Phi: []float64{0, -1}, Multiplier: []float64{1, math.Exp(-1)}, Mu: []float64{0, 0}}}
	common := []string{"day int64 m", "campaign int64 m", "rows int64 m", "wins int64 m", "budget float64 m",
		"utility float64 m", "value float64 m", "spend float64 m", "tau float64 m", "binding uint8 m", "won_sha256 uint8 m,32"}
	want := map[Kind][]string{
		None: common,
		PID:  append(slices.Clone(common), "phi float64 m,2", "multiplier float64 m,2"),
		Dual: append(slices.Clone(common), "mu float64 m,2"),
	}
	for kind, specs := range want {
		dir := filepath.Join(t.TempDir(), "replay")
		if _, err := WriteReplay(dir, days, kind, 2, map[string]any{"pacer": kind.String()}); err != nil {
			t.Fatal(err)
		}
		table, err := ReadTable(dir, "replay")
		if err != nil {
			t.Fatal(err)
		}
		dims, err := table.Expect(specs...)
		if err != nil || dims["m"] != 1 {
			t.Errorf("%s: %v, m %d", kind, err, dims["m"])
		}
	}
}

// TestStandardLibraryOnly keeps the pacers to the standard library without cgo (D053).
func TestStandardLibraryOnly(t *testing.T) {
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		f, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.ImportsOnly)
		if err != nil {
			t.Fatal(err)
		}
		for _, imp := range f.Imports {
			path, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				t.Fatal(err)
			}
			if path == "C" || strings.Contains(strings.Split(path, "/")[0], ".") {
				t.Errorf("%s imports %s", file, path)
			}
		}
	}
}
