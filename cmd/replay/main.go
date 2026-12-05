// Command replay scores rows through ONNX Runtime and replays the bids under daily campaign
// budgets with the pacers of METHODS 10 (METHODS 11; D051 to D057).
//
//	replay score --library LIB --exports records/exports.json --rows DIR --graph FILE --out DIR
//	replay run --library LIB --rows DIR --scores DIR [--scores DIR] --plan DIR
//	    --config FILE --pacer none|pid|dual --index I --r 0.25|0.5 --model lr|prod|esmm
//	    [--seed S] --commit SHA --out DIR --record FILE
//	replay versions --library LIB
//	replay time --library LIB --exports records/exports.json --rows DIR --graphs DIR
//	    --commit SHA --out records/timing.json
//
// Every mode checks the versions of PREREGISTRATION 13 before it reads data. score writes a
// scores table of record of a graph that records/exports.json lists; run writes a replay table
// and a record of its totals; versions runs the checks alone, prints the versions as one JSON
// line and reads no table, so that the main read can run them before its entry (D080); time
// measures Go's scoring time of METHODS 11 and writes records/timing.json (D059, D089). The
// model decides the scores tables and the output that bids (D051): LR's p, ESMM's pctcvr, and
// for PROD the float32 product of CTR-DeepFM's and CVR-DeepFM's p, each table scored from the
// rows table with the model's graph of the seed.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"

	"github.com/sHyanorn/bidding-lab/pacing"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "replay:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("expected a mode: score, run, versions or time")
	}
	switch args[0] {
	case "score":
		return scoreMode(args[1:])
	case "run":
		return runMode(args[1:])
	case "versions":
		return versionsMode(args[1:], os.Stdout)
	case "time":
		return timeMode(args[1:])
	}
	return fmt.Errorf("mode %q: expected score, run, versions or time", args[0])
}

// versionsMode runs the checks of D070 and writes the versions to out as one JSON line.
func versionsMode(args []string, out io.Writer) error {
	fs := flag.NewFlagSet("versions", flag.ContinueOnError)
	library := fs.String("library", "", "libonnxruntime.so.1.31.1 from the onnxruntime wheel")
	if err := required(fs, args, "library"); err != nil {
		return err
	}
	v, err := checkVersions(*library)
	if err != nil {
		return err
	}
	info, _ := debug.ReadBuildInfo()
	revision, modified := buildVCS(info)
	raw, err := json.Marshal(map[string]string{
		"go": v.Go, "onnxruntime_go": v.OnnxruntimeGo, "onnxruntime": v.Onnxruntime,
		"library_sha256": v.LibrarySHA256, "vcs_revision": revision, "vcs_modified": modified,
	})
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(out, string(raw))
	return err
}

// buildVCS is the commit the binary was built from and whether its tree had changes, as `go
// build` records them inside a git checkout; empty strings when the build recorded none. The
// pipeline runs only a binary built at the commit it records (D092).
func buildVCS(info *debug.BuildInfo) (revision, modified string) {
	if info == nil {
		return "", ""
	}
	for _, s := range info.Settings {
		switch s.Key {
		case "vcs.revision":
			revision = s.Value
		case "vcs.modified":
			modified = s.Value
		}
	}
	return revision, modified
}

// required parses the flags and refuses an empty value of any flag named.
func required(fs *flag.FlagSet, args []string, names ...string) error {
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected arguments %v", fs.Args())
	}
	for _, name := range names {
		if fs.Lookup(name).Value.String() == "" {
			return fmt.Errorf("--%s is required", name)
		}
	}
	return nil
}

func scoreMode(args []string) error {
	fs := flag.NewFlagSet("score", flag.ContinueOnError)
	library := fs.String("library", "", "libonnxruntime.so.1.31.1 from the onnxruntime wheel")
	exports := fs.String("exports", "", "records/exports.json, which lists the graph")
	rowsDir := fs.String("rows", "", "rows table")
	graph := fs.String("graph", "", "ONNX graph")
	out := fs.String("out", "", "scores table to write")
	if err := required(fs, args, "library", "exports", "rows", "graph", "out"); err != nil {
		return err
	}
	v, err := checkVersions(*library)
	if err != nil {
		return err
	}
	graphSHA, recorded, err := graphOfRecord(*exports, filepath.Base(*graph))
	if err != nil {
		return err
	}
	data, err := os.ReadFile(*graph)
	if err != nil {
		return err
	}
	if got := sha256Hex(data); got != graphSHA {
		return fmt.Errorf("%s: SHA-256 %s; %s has %s", *graph, got, *exports, graphSHA)
	}
	names, err := graphOutputs(data)
	if err != nil {
		return fmt.Errorf("%s: %w", *graph, err)
	}
	if !slices.Equal(names, recorded) {
		return fmt.Errorf("%s: outputs %v; %s has %v", *graph, names, *exports, recorded)
	}
	rows, err := pacing.ReadRows(*rowsDir)
	if err != nil {
		return err
	}
	outputs, err := score(data, names, rows.X)
	if err != nil {
		return err
	}
	n := int64(len(rows.Timestamp))
	cols := make([]pacing.OutColumn, len(names))
	for j, name := range names {
		cols[j] = pacing.OutColumn{Name: name, Shape: []int64{n}, Data: outputs[j]}
	}
	meta := map[string]any{
		"graph": filepath.Base(*graph), "graph_sha256": graphSHA, "rows": rows.Table.SHA256,
		"batch": batch, "scorer": "go", "versions": v,
	}
	sha, err := pacing.WriteTable(*out, "scores", cols, meta)
	if err != nil {
		return err
	}
	fmt.Println(sha)
	return nil
}

type list []string

func (l *list) String() string     { return strings.Join(*l, ",") }
func (l *list) Set(s string) error { *l = append(*l, s); return nil }

var commitPattern = regexp.MustCompile(`^[0-9a-f]{40}$`)

func runMode(args []string) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	library := fs.String("library", "", "libonnxruntime.so.1.31.1 from the onnxruntime wheel")
	rowsDir := fs.String("rows", "", "rows table")
	var scoreDirs list
	fs.Var(&scoreDirs, "scores", "scores table; twice for PROD, CTR-DeepFM then CVR-DeepFM")
	planDir := fs.String("plan", "", "plan table")
	configPath := fs.String("config", "", "config/pacing.json")
	pacerName := fs.String("pacer", "", "none, pid or dual")
	index := fs.String("index", "", "configuration index; 0 for none")
	share := fs.String("r", "", "budget as a share of logged spend: 0.25 or 0.5")
	model := fs.String("model", "", "lr, prod or esmm")
	seed := fs.String("seed", "", "seed of the model's fit; none for LR, which has one fit")
	commit := fs.String("commit", "", "commit of the code")
	out := fs.String("out", "", "replay table to write")
	record := fs.String("record", "", "record of the totals to write")
	if err := required(fs, args, "library", "rows", "scores", "plan", "config", "pacer",
		"index", "r", "model", "commit", "out", "record"); err != nil {
		return err
	}
	kind, err := pacing.ParseKind(*pacerName)
	if err != nil {
		return err
	}
	idx, err := strconv.Atoi(*index)
	if err != nil {
		return fmt.Errorf("--index: %w", err)
	}
	r, err := strconv.ParseFloat(*share, 64)
	if err != nil || (r != 0.25 && r != 0.5) {
		return fmt.Errorf("--r %q: expected 0.25 or 0.5", *share)
	}
	bids, ok := bidOutput[*model]
	if !ok {
		return fmt.Errorf("--model %q: expected lr, prod or esmm", *model)
	}
	var seedValue any
	if *seed != "" {
		s, err := strconv.Atoi(*seed)
		if err != nil || s < 0 {
			return fmt.Errorf("--seed %q: expected a whole number", *seed)
		}
		seedValue = s
	}
	if (*seed == "") != (*model == "lr") {
		return fmt.Errorf("--model %s with --seed %q: LR has no seed, the networks have one", *model, *seed)
	}
	graphs := graphPatterns(*model, *seed)
	if len(scoreDirs) != len(graphs) {
		return fmt.Errorf("--model %s needs %d --scores, got %d", *model, len(graphs), len(scoreDirs))
	}
	if !commitPattern.MatchString(*commit) {
		return fmt.Errorf("--commit %q: expected 40 lower-case hex digits", *commit)
	}
	if _, err := os.Stat(*record); err == nil {
		return fmt.Errorf("%s: already exists", *record)
	}

	v, err := checkVersions(*library)
	if err != nil {
		return err
	}
	config, err := pacing.ReadConfig(*configPath)
	if err != nil {
		return err
	}
	pacer, err := config.Pacer(kind, idx)
	if err != nil {
		return err
	}
	rows, err := pacing.ReadRows(*rowsDir)
	if err != nil {
		return err
	}
	scores, scoreSHAs, err := readScores(scoreDirs, graphs, bids, rows.Table.SHA256, len(rows.Timestamp))
	if err != nil {
		return err
	}
	plan, planTable, err := pacing.ReadPlan(*planDir)
	if err != nil {
		return err
	}
	if err := checkPlanDays(rows.Table.Header.Meta, planTable.Header.Meta, plan.Slices); err != nil {
		return err
	}
	settings := pacing.Settings{R: r, YBar: config.YBar, PhiLow: config.PhiLow, MuHigh: config.MuHigh, MinRows: pacing.MinRows}
	days, totals, err := pacing.Run(rows.Rows, scores, plan, pacer, settings)
	if err != nil {
		return err
	}

	totalsJSON := map[string]any{
		"campaign_days": totals.CampaignDays, "binding": totals.Binding, "wins": totals.Wins,
		"utility": totals.Utility, "value": totals.Value, "spend": totals.Spend,
	}
	inputs := map[string]any{
		"model": *model, "seed": seedValue, "r": r, "pacer": kind.String(), "index": idx,
		"slices": plan.Slices, "rows_sha256": rows.Table.SHA256, "scores_sha256": scoreSHAs,
		"plan_sha256": planTable.SHA256, "config_sha256": config.SHA256, "versions": v,
	}
	meta := map[string]any{"replayer": "go", "totals": totalsJSON}
	for k, x := range inputs {
		meta[k] = x
	}
	replaySHA, err := pacing.WriteReplay(*out, days, kind, plan.Slices, meta)
	if err != nil {
		return err
	}
	line := map[string]any{"replay_sha256": replaySHA, "commit": *commit}
	for k, x := range inputs {
		line[k] = x
	}
	for k, x := range totalsJSON {
		line[k] = x
	}
	raw, err := json.MarshalIndent(line, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(*record, append(raw, '\n'), 0o644)
}

// bidOutput is the output each model bids with (D051).
var bidOutput = map[string]string{"lr": "p", "prod": "p", "esmm": "pctcvr"}

// graphPatterns are the float32 graphs a model bids with, as patterns of their file names (D051,
// D055): LR's selected trial; ESMM's fit of the seed; PROD's CTR-DeepFM, then CVR-DeepFM, fits.
func graphPatterns(model, seed string) []*regexp.Regexp {
	kinds := map[string][]string{"prod": {"ctr-deepfm", "cvr-deepfm"}, "esmm": {"esmm"}}[model]
	if model == "lr" {
		return []*regexp.Regexp{regexp.MustCompile(`^trial-lr-\d+\.onnx$`)}
	}
	out := make([]*regexp.Regexp, len(kinds))
	for i, kind := range kinds {
		out[i] = regexp.MustCompile(`^final-` + kind + `-\d+-seed` + regexp.QuoteMeta(seed) + `\.onnx$`)
	}
	return out
}

// checkPlanDays requires the plan of METHODS 10 for the rows' days: plan days 0 to 18 for rows of
// validation days 19 to 21, 0 to 21 for rows of test days 22 to 28, and the meta's slices.
func checkPlanDays(rowsMeta, planMeta map[string]any, width int) error {
	days, _ := rowsMeta["days"].([]any)
	within := func(first, last float64) bool {
		for _, d := range days {
			if f, ok := d.(float64); !ok || f < first || f > last {
				return false
			}
		}
		return len(days) > 0
	}
	var expected []any
	switch {
	case within(19, 21):
		expected = []any{0.0, 18.0}
	case within(22, 28):
		expected = []any{0.0, 21.0}
	}
	found, _ := planMeta["plan_days"].([]any)
	if expected == nil || !slices.Equal(found, expected) || planMeta["slices"] != float64(width) {
		return fmt.Errorf("rows of days %v with a plan of days %v and %v slices in its meta, %d in its columns; expected plan days %v",
			rowsMeta["days"], planMeta["plan_days"], planMeta["slices"], width, expected)
	}
	return nil
}

// readScores reads the bidding output of each scores table, which must have been scored from the
// rows table with the graph its pattern names, and returns the scores as float64: the one
// table's, or the float32 product of the two tables' (PROD, D051).
func readScores(dirs []string, graphs []*regexp.Regexp, output, rowsSHA string, n int) ([]float64, []string, error) {
	var columns [][]float32
	var shas []string
	for i, dir := range dirs {
		t, err := pacing.ReadTable(dir, "scores")
		if err != nil {
			return nil, nil, err
		}
		if t.Header.Meta["rows"] != rowsSHA {
			return nil, nil, fmt.Errorf("%s: scored from rows table %v, expected %s", dir, t.Header.Meta["rows"], rowsSHA)
		}
		if g, _ := t.Header.Meta["graph"].(string); !graphs[i].MatchString(g) {
			return nil, nil, fmt.Errorf("%s: scores of graph %q, expected %s", dir, g, graphs[i])
		}
		values, err := pacing.Values[float32](t, output)
		if err != nil {
			return nil, nil, err
		}
		if len(values) != n {
			return nil, nil, fmt.Errorf("%s: %d scores for %d rows", dir, len(values), n)
		}
		columns = append(columns, values)
		shas = append(shas, t.SHA256)
	}
	p := columns[0]
	if len(columns) == 2 {
		p = make([]float32, len(columns[0]))
		for i := range p {
			p[i] = float32(columns[0][i] * columns[1][i])
		}
	}
	scores := make([]float64, len(p))
	for i, x := range p {
		scores[i] = float64(x)
	}
	return scores, shas, nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

type graphFile struct {
	File   string `json:"file"`
	SHA256 string `json:"sha256"`
}

// exportedGraph is a graph entry of records/exports.json: a model's outputs and its float32 and
// int8 files; the int8 file is empty when the int8 call raised (D055).
type exportedGraph struct {
	Outputs []string  `json:"outputs"`
	Float32 graphFile `json:"float32"`
	Int8    graphFile `json:"int8"`
}

func readExports(exports string) ([]exportedGraph, error) {
	raw, err := os.ReadFile(exports)
	if err != nil {
		return nil, err
	}
	var record struct {
		Graphs []exportedGraph `json:"graphs"`
	}
	if err := json.Unmarshal(raw, &record); err != nil {
		return nil, fmt.Errorf("%s: %w", exports, err)
	}
	return record.Graphs, nil
}

// graphOfRecord returns the SHA-256 and output names that records/exports.json holds for the
// graph file named file, float32 or int8 (D055).
func graphOfRecord(exports, file string) (string, []string, error) {
	graphs, err := readExports(exports)
	if err != nil {
		return "", nil, err
	}
	for _, g := range graphs {
		for _, kind := range []graphFile{g.Float32, g.Int8} {
			if kind.File == file {
				return kind.SHA256, g.Outputs, nil
			}
		}
	}
	return "", nil, fmt.Errorf("%s: not a graph of %s", file, exports)
}
