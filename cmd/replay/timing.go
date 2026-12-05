package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"

	ort "github.com/yalue/onnxruntime_go"

	"github.com/sHyanorn/bidding-lab/pacing"
)

// Go's scoring time of METHODS 11 (D059, D089).
var (
	// timingRows is the first rows of the validation rows table that every pass scores: 400
	// batches of 256. Tests set fewer.
	timingRows = 102400
	// loadavgPath gives the 1-minute load average; tests point it at a file of their own.
	loadavgPath = "/proc/loadavg"
)

const (
	timedPasses = 5
	// The pass starts only below this 1-minute load average (D059).
	loadLimit = 0.5
)

var timingBatches = []int{1, 256}

// timingCell is one graph file at one batch.
type timingCell struct {
	model, file, sha256, kind string
	graph                     []byte
	names                     []string
	batch                     int
}

// passer scores the rows once and returns the time from the first Run call to the last output
// copied out.
type passer interface {
	timed(now func() time.Time) (time.Duration, error)
}

// opener readies a cell's session and inputs; close releases them.
type opener func(c timingCell) (p passer, close func() error, err error)

type cellTiming struct {
	Model             string  `json:"model"`
	Graph             string  `json:"graph"`
	GraphSHA256       string  `json:"graph_sha256"`
	Kind              string  `json:"kind"`
	Batch             int     `json:"batch"`
	PassNanoseconds   []int64 `json:"pass_nanoseconds"`
	MedianNanoseconds int64   `json:"median_nanoseconds"`
	MsPer1000Rows     float64 `json:"ms_per_1000_rows"`
}

type prodTiming struct {
	Kind          string  `json:"kind"`
	Batch         int     `json:"batch"`
	MsPer1000Rows float64 `json:"ms_per_1000_rows"`
}

type timingRecord struct {
	RowsTable  string       `json:"rows_table"`
	Rows       int          `json:"rows"`
	Passes     int          `json:"passes"`
	Cells      []cellTiming `json:"cells"`
	Prod       []prodTiming `json:"prod"`
	LoadBefore float64      `json:"load_before"`
	LoadAfter  float64      `json:"load_after"`
	UTCStart   string       `json:"utc_start"`
	UTCEnd     string       `json:"utc_end"`
	CPU        string       `json:"cpu"`
	Versions   versions     `json:"versions"`
	Commit     string       `json:"commit"`
}

func timeMode(args []string) error {
	fs := flag.NewFlagSet("time", flag.ContinueOnError)
	library := fs.String("library", "", "libonnxruntime.so.1.31.1 from the onnxruntime wheel")
	exports := fs.String("exports", "", "records/exports.json, which lists the graphs")
	rowsDir := fs.String("rows", "", "the validation rows table")
	graphs := fs.String("graphs", "", "directory of the graphs")
	commit := fs.String("commit", "", "commit of the code")
	out := fs.String("out", "", "records/timing.json")
	if err := required(fs, args, "library", "exports", "rows", "graphs", "commit", "out"); err != nil {
		return err
	}
	if !commitPattern.MatchString(*commit) {
		return fmt.Errorf("--commit %q: expected 40 lower-case hex digits", *commit)
	}
	if _, err := os.Stat(*out); err == nil {
		return fmt.Errorf("%s: already exists", *out)
	}
	v, err := checkVersions(*library)
	if err != nil {
		return err
	}
	cells, err := timingCells(*exports, *graphs)
	if err != nil {
		return err
	}
	rows, err := pacing.ReadRows(*rowsDir)
	if err != nil {
		return err
	}
	if days, _ := rows.Table.Header.Meta["days"].([]any); !slices.Equal(days, []any{19.0, 20.0, 21.0}) {
		return fmt.Errorf("%s: rows of days %v; expected the validation days 19 to 21", *rowsDir, rows.Table.Header.Meta["days"])
	}
	if n := len(rows.Timestamp); n < timingRows {
		return fmt.Errorf("%s: %d rows, fewer than %d", *rowsDir, n, timingRows)
	}
	x := rows.X[:timingRows*pacing.Fields]
	record, err := timing(cells, sessionOpener(x), time.Now)
	if err != nil {
		return err
	}
	record.RowsTable, record.Versions, record.Commit = rows.Table.SHA256, v, *commit
	if record.CPU, err = cpuModel(); err != nil {
		return err
	}
	raw, err := json.MarshalIndent(record, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(*out, append(raw, '\n'), 0o644)
}

// timingCells lists the cells of D059 in order: LR, CTR-DeepFM, CVR-DeepFM and ESMM at seed 0,
// each float32 then int8, each at batch 1 then 256. Each graph must be the one file of its
// pattern among records/exports.json's float32 graphs, with the SHA-256 and outputs recorded
// there. A graph whose int8 call raised has no int8 file and is timed at float32 only (D055).
func timingCells(exports, dir string) ([]timingCell, error) {
	recorded, err := readExports(exports)
	if err != nil {
		return nil, err
	}
	patterns := slices.Concat(graphPatterns("lr", ""), graphPatterns("prod", "0"), graphPatterns("esmm", "0"))
	models := []string{"lr", "ctr-deepfm", "cvr-deepfm", "esmm"}
	var cells []timingCell
	for i, pattern := range patterns {
		var found []exportedGraph
		for _, g := range recorded {
			if pattern.MatchString(g.Float32.File) {
				found = append(found, g)
			}
		}
		if len(found) != 1 {
			return nil, fmt.Errorf("%s: %d float32 graphs match %s, expected 1", exports, len(found), pattern)
		}
		g := found[0]
		for _, kind := range []struct {
			name string
			file graphFile
		}{{"float32", g.Float32}, {"int8", g.Int8}} {
			if kind.file.File == "" {
				continue
			}
			data, err := os.ReadFile(filepath.Join(dir, kind.file.File))
			if err != nil {
				return nil, err
			}
			if got := sha256Hex(data); got != kind.file.SHA256 {
				return nil, fmt.Errorf("%s: SHA-256 %s; %s has %s", kind.file.File, got, exports, kind.file.SHA256)
			}
			names, err := graphOutputs(data)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", kind.file.File, err)
			}
			if !slices.Equal(names, g.Outputs) {
				return nil, fmt.Errorf("%s: outputs %v; %s has %v", kind.file.File, names, exports, g.Outputs)
			}
			for _, b := range timingBatches {
				cells = append(cells, timingCell{models[i], kind.file.File, kind.file.SHA256, kind.name, data, names, b})
			}
		}
	}
	return cells, nil
}

// timing times every cell after checking the load, and sums PROD's two graphs per kind and batch.
func timing(cells []timingCell, open opener, now func() time.Time) (*timingRecord, error) {
	before, err := loadAverage()
	if err != nil {
		return nil, err
	}
	if before >= loadLimit {
		return nil, fmt.Errorf("1-minute load average %v; the timing starts only below %v", before, loadLimit)
	}
	record := &timingRecord{Rows: timingRows, Passes: timedPasses, LoadBefore: before, UTCStart: utc(now())}
	for _, c := range cells {
		p, closeCell, err := open(c)
		if err != nil {
			return nil, fmt.Errorf("%s at batch %d: %w", c.file, c.batch, err)
		}
		passes, err := timeCell(p, now)
		err = errors.Join(err, closeCell())
		if err != nil {
			return nil, fmt.Errorf("%s at batch %d: %w", c.file, c.batch, err)
		}
		ns := make([]int64, len(passes))
		for i, d := range passes {
			ns[i] = d.Nanoseconds()
		}
		m := median(passes)
		record.Cells = append(record.Cells, cellTiming{c.model, c.file, c.sha256, c.kind, c.batch, ns,
			m.Nanoseconds(), msPer1000Rows(m, timingRows)})
	}
	record.UTCEnd = utc(now())
	if record.LoadAfter, err = loadAverage(); err != nil {
		return nil, err
	}
	for _, kind := range []string{"float32", "int8"} {
		for _, b := range timingBatches {
			var parts []float64
			for _, c := range record.Cells {
				if (c.Model == "ctr-deepfm" || c.Model == "cvr-deepfm") && c.Kind == kind && c.Batch == b {
					parts = append(parts, c.MsPer1000Rows)
				}
			}
			if len(parts) == 2 {
				record.Prod = append(record.Prod, prodTiming{kind, b, parts[0] + parts[1]})
			}
		}
	}
	return record, nil
}

// timeCell runs one untimed pass, then the timed passes, and returns the timed passes' times.
func timeCell(p passer, now func() time.Time) ([]time.Duration, error) {
	if _, err := p.timed(now); err != nil {
		return nil, err
	}
	passes := make([]time.Duration, timedPasses)
	for i := range passes {
		d, err := p.timed(now)
		if err != nil {
			return nil, err
		}
		passes[i] = d
	}
	return passes, nil
}

// median of an odd number of times: the middle one.
func median(d []time.Duration) time.Duration {
	sorted := slices.Clone(d)
	slices.Sort(sorted)
	return sorted[len(sorted)/2]
}

// msPer1000Rows is a pass time over rows rows, in milliseconds per 1,000 rows: the median over
// 102.4 for 102,400 rows.
func msPer1000Rows(d time.Duration, rows int) float64 {
	return float64(d.Nanoseconds()) / 1e6 / (float64(rows) / 1000)
}

func utc(t time.Time) string {
	return t.UTC().Format("2006-01-02T15:04:05Z")
}

// loadAverage is the first field of /proc/loadavg.
func loadAverage() (float64, error) {
	raw, err := os.ReadFile(loadavgPath)
	if err != nil {
		return 0, err
	}
	fields := strings.Fields(string(raw))
	if len(fields) == 0 {
		return 0, fmt.Errorf("%s: empty", loadavgPath)
	}
	load, err := strconv.ParseFloat(fields[0], 64)
	if err != nil {
		return 0, fmt.Errorf("%s: %w", loadavgPath, err)
	}
	return load, nil
}

// cpuModel is the first "model name" of /proc/cpuinfo, as the Python records give it.
func cpuModel() (string, error) {
	raw, err := os.ReadFile("/proc/cpuinfo")
	if err != nil {
		return "", err
	}
	for line := range strings.Lines(string(raw)) {
		if key, value, ok := strings.Cut(line, ":"); ok && strings.TrimSpace(key) == "model name" {
			return strings.TrimSpace(value), nil
		}
	}
	return "", errors.New("/proc/cpuinfo: no model name")
}

// sessionOpener readies each cell with D055's session and its rows as input tensors made before
// the passes, so that a timed pass holds the Run calls and the copies of their outputs only.
func sessionOpener(x []int64) opener {
	return func(c timingCell) (passer, func() error, error) {
		session, closeSession, err := newSession(c.graph, c.names)
		if err != nil {
			return nil, nil, err
		}
		p := &sessionPass{session: session}
		closeAll := func() error {
			var errs []error
			for _, input := range p.inputs {
				errs = append(errs, input.Destroy())
			}
			return errors.Join(append(errs, closeSession())...)
		}
		n := len(x) / pacing.Fields
		for start := 0; start < n; start += c.batch {
			rows := min(c.batch, n-start)
			input, err := ort.NewTensor(ort.NewShape(int64(rows), pacing.Fields), x[start*pacing.Fields:(start+rows)*pacing.Fields])
			if err != nil {
				return nil, nil, errors.Join(err, closeAll())
			}
			p.inputs = append(p.inputs, input)
			p.rows = append(p.rows, rows)
		}
		p.out = make([][]float32, len(c.names))
		for j := range p.out {
			p.out[j] = make([]float32, n)
		}
		return p, closeAll, nil
	}
}

type sessionPass struct {
	session *ort.DynamicAdvancedSession
	inputs  []*ort.Tensor[int64]
	rows    []int
	out     [][]float32
}

func (p *sessionPass) timed(now func() time.Time) (time.Duration, error) {
	var first, last time.Time
	start := 0
	for i, input := range p.inputs {
		values := make([]ort.Value, len(p.out))
		if i == 0 {
			first = now()
		}
		if err := p.session.Run([]ort.Value{input}, values); err != nil {
			return 0, err
		}
		for j, v := range values {
			t, ok := v.(*ort.Tensor[float32])
			if !ok || !t.GetShape().Equals(ort.NewShape(int64(p.rows[i]))) {
				return 0, fmt.Errorf("output %d: %T of shape %v, expected float32 [%d]", j, v, v.GetShape(), p.rows[i])
			}
			copy(p.out[j][start:], t.GetData())
		}
		if i == len(p.inputs)-1 {
			last = now()
		}
		for _, v := range values {
			if err := v.Destroy(); err != nil {
				return 0, err
			}
		}
		start += p.rows[i]
	}
	return last.Sub(first), nil
}
