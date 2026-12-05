package main

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sHyanorn/bidding-lab/pacing"
)

// fakeClock returns base, then base plus each gap in turn, one per call.
func fakeClock(gaps ...time.Duration) func() time.Time {
	t := time.Date(2026, 12, 5, 0, 0, 0, 0, time.UTC)
	return func() time.Time {
		now := t
		if len(gaps) > 0 {
			t, gaps = t.Add(gaps[0]), gaps[1:]
		}
		return now
	}
}

// clockPass reads the clock at its first Run and after its last copy, as sessionPass does.
type clockPass struct{ calls int }

func (p *clockPass) timed(now func() time.Time) (time.Duration, error) {
	p.calls++
	first := now()
	return now().Sub(first), nil
}

// passGaps gives fakeClock's gaps for passes of the given times, a second apart: each pass
// reads the clock at its start and end.
func passGaps(passes ...time.Duration) []time.Duration {
	var gaps []time.Duration
	for _, d := range passes {
		gaps = append(gaps, d, time.Second)
	}
	return gaps
}

func writeLoad(t *testing.T, load string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "loadavg")
	if err := os.WriteFile(path, []byte(load+" 0.20 0.10 1/300 4242\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	old := loadavgPath
	loadavgPath = path
	t.Cleanup(func() { loadavgPath = old })
}

// TestTheMedianOfFivePassesAfterAnUntimedOne: the untimed pass of 100 ms is left out, the median
// of 50, 1, 4, 2 and 3 ms is 3 ms (their mean is 12), and 3 ms over 102,400 rows is
// 3 / 102.4 = 0.029296875 ms per 1,000 rows.
func TestTheMedianOfFivePassesAfterAnUntimedOne(t *testing.T) {
	ms := time.Millisecond
	p := &clockPass{}
	passes, err := timeCell(p, fakeClock(passGaps(100*ms, 50*ms, ms, 4*ms, 2*ms, 3*ms)...))
	if err != nil {
		t.Fatal(err)
	}
	if p.calls != 6 || !slices.Equal(passes, []time.Duration{50 * ms, ms, 4 * ms, 2 * ms, 3 * ms}) {
		t.Fatalf("%d passes run, timed %v", p.calls, passes)
	}
	if m := median(passes); m != 3*ms {
		t.Errorf("median %v", m)
	}
	if got := msPer1000Rows(3*ms, 102400); got != 0.029296875 {
		t.Errorf("per 1,000 rows: %v", got)
	}

	writeLoad(t, "0.00")
	cells := []timingCell{{model: "esmm", file: "g.onnx", kind: "float32", batch: 256}}
	open := func(timingCell) (passer, func() error, error) { return &clockPass{}, func() error { return nil }, nil }
	gaps := append([]time.Duration{0}, passGaps(100*ms, 50*ms, ms, 4*ms, 2*ms, 3*ms)...)
	record, err := timing(cells, open, fakeClock(gaps...))
	if err != nil {
		t.Fatal(err)
	}
	c := record.Cells[0]
	if !slices.Equal(c.PassNanoseconds, []int64{50e6, 1e6, 4e6, 2e6, 3e6}) || c.MedianNanoseconds != 3e6 ||
		c.MsPer1000Rows != 0.029296875 || record.Rows != 102400 {
		t.Errorf("cell %+v of %d rows", c, record.Rows)
	}
}

// TestTimingRefusesALoadOfHalfOrMore: the load is read before the first cell opens.
func TestTimingRefusesALoadOfHalfOrMore(t *testing.T) {
	cells := []timingCell{{model: "lr", file: "g.onnx", kind: "float32", batch: 1}}
	for load, starts := range map[string]bool{"0.49": true, "0.50": false, "0.51": false, "2.75": false, "x": false} {
		writeLoad(t, load)
		opened := 0
		open := func(timingCell) (passer, func() error, error) {
			opened++
			return &clockPass{}, func() error { return nil }, nil
		}
		record, err := timing(cells, open, time.Now)
		if (err == nil) != starts || (opened > 0) != starts {
			t.Errorf("load %s: opened %d cells, error %v", load, opened, err)
		}
		if starts && record.LoadBefore != 0.49 {
			t.Errorf("load before %v", record.LoadBefore)
		}
	}
}

// TestTimeModeChecksVersionsBeforeAnyTableOrGraph: with another library file the mode stops on
// the library, before it looks for the exports record, the graphs or the rows.
func TestTimeModeChecksVersionsBeforeAnyTableOrGraph(t *testing.T) {
	dir := t.TempDir()
	other := filepath.Join(dir, "libonnxruntime.so.1.31.1")
	if err := os.WriteFile(other, make([]byte, libraryBytes), 0o644); err != nil {
		t.Fatal(err)
	}
	missing := filepath.Join(dir, "missing")
	err := timeMode([]string{"--library", other, "--exports", missing, "--rows", missing, "--graphs", missing,
		"--commit", strings.Repeat("c", 40), "--out", filepath.Join(dir, "timing.json")})
	if err == nil || !strings.Contains(err.Error(), "library") {
		t.Errorf("error %v, expected the library's", err)
	}
}

// TestTimeModeOnSyntheticGraphs runs the mode on the small graphs of the synthetic run, at 512
// rows: 16 cells in D059's order, each with five passes, its median and the time per 1,000 rows,
// and PROD as the sum of its two graphs.
func TestTimeModeOnSyntheticGraphs(t *testing.T) {
	lib := library(t)
	if _, err := checkVersions(lib); err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	python(t, `
import pathlib, sys
from bidding_lab import synthetic
synthetic.serving_run(pathlib.Path(sys.argv[1]))
`, dir)
	old := timingRows
	timingRows = 512
	t.Cleanup(func() { timingRows = old })
	writeLoad(t, "0.00")
	exports := filepath.Join(dir, "repo", "records", "exports.json")
	out := filepath.Join(dir, "timing.json")
	commit := strings.Repeat("c", 40)
	args := func(rows, out string) []string {
		return []string{"--library", lib, "--exports", exports, "--rows", rows,
			"--graphs", filepath.Join(dir, "graphs"), "--commit", commit, "--out", out}
	}
	if err := timeMode(args(filepath.Join(dir, "rows"), out)); err != nil {
		t.Fatal(err)
	}
	var record timingRecord
	readJSON(t, out, &record)
	var order []string
	for _, c := range record.Cells {
		order = append(order, fmt.Sprintf("%s %s %d", c.Graph, c.Kind, c.Batch))
		sorted := slices.Sorted(slices.Values(c.PassNanoseconds))
		if len(c.PassNanoseconds) != 5 || sorted[0] <= 0 || c.MedianNanoseconds != sorted[2] ||
			c.MsPer1000Rows != float64(sorted[2])/1e6/0.512 {
			t.Errorf("cell %+v", c)
		}
	}
	var want []string
	for _, g := range []string{"trial-lr-1", "final-ctr-deepfm-37-seed0", "final-cvr-deepfm-64-seed0", "final-esmm-38-seed0"} {
		for _, kind := range []string{"float32", "int8"} {
			file := g + ".onnx"
			if kind == "int8" {
				file = g + ".int8.onnx"
			}
			want = append(want, file+" "+kind+" 1", file+" "+kind+" 256")
		}
	}
	if !slices.Equal(order, want) {
		t.Errorf("cells %v, expected %v", order, want)
	}
	if len(record.Prod) != 4 {
		t.Fatalf("prod %+v", record.Prod)
	}
	for i, p := range record.Prod {
		ctr, cvr := record.Cells[4+i], record.Cells[8+i]
		if p.Kind != ctr.Kind || p.Batch != ctr.Batch || p.MsPer1000Rows != ctr.MsPer1000Rows+cvr.MsPer1000Rows {
			t.Errorf("prod %+v from %+v and %+v", p, ctr, cvr)
		}
	}
	rows, err := pacing.ReadRows(filepath.Join(dir, "rows"))
	if err != nil {
		t.Fatal(err)
	}
	if record.RowsTable != rows.Table.SHA256 || record.Rows != 512 || record.Commit != commit ||
		record.Versions.LibrarySHA256 != librarySHA256 || record.CPU == "" || record.UTCStart == "" {
		t.Errorf("record %+v", record)
	}
	raw, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	var keys map[string]any
	if err := json.Unmarshal(raw, &keys); err != nil {
		t.Fatal(err)
	}
	if len(keys) != 12 {
		t.Errorf("keys %v", slices.Sorted(maps.Keys(keys)))
	}

	if timeMode(args(filepath.Join(dir, "rows"), out)) == nil {
		t.Error("overwrote an existing record")
	}
	timingRows = len(rows.Timestamp) + 1
	if err := timeMode(args(filepath.Join(dir, "rows"), filepath.Join(dir, "more.json"))); err == nil ||
		!strings.Contains(err.Error(), "fewer than") {
		t.Errorf("more rows than the table holds: %v", err)
	}
	timingRows = 512
	if err := timeMode(args(filepath.Join(dir, "plan-days-00-18-slices-24"), filepath.Join(dir, "plan.json"))); err == nil {
		t.Error("timed on a table that is not a rows table")
	}
	n := int64(len(rows.Timestamp))
	if _, err := pacing.WriteTable(filepath.Join(dir, "rows-day-0"), "rows", []pacing.OutColumn{
		{Name: "x", Shape: []int64{n, pacing.Fields}, Data: rows.X},
		{Name: "timestamp", Shape: []int64{n}, Data: rows.Timestamp},
		{Name: "campaign", Shape: []int64{n}, Data: rows.Campaign},
		{Name: "cost", Shape: []int64{n}, Data: rows.Cost},
		{Name: "cpo", Shape: []int64{n}, Data: rows.Cpo},
		{Name: "y", Shape: []int64{n}, Data: rows.Y},
	}, map[string]any{"days": []int{0}}); err != nil {
		t.Fatal(err)
	}
	if err := timeMode(args(filepath.Join(dir, "rows-day-0"), filepath.Join(dir, "day-0.json"))); err == nil ||
		!strings.Contains(err.Error(), "validation days") {
		t.Errorf("rows of day 0: %v", err)
	}
}
