// Command replay scores rows through ONNX Runtime and replays the bids under daily campaign
// budgets with the pacers of METHODS 10 (METHODS 11; D051 to D057).
//
//	replay score --library LIB --rows DIR --graph FILE --out DIR
//	replay run --library LIB --rows DIR --scores DIR [--scores DIR] --output NAME --plan DIR
//	    --config FILE --pacer none|pid|dual --index I --r 0.25|0.5 --model NAME --seed S
//	    --commit SHA --out DIR --record FILE
//
// Every mode checks the versions of PREREGISTRATION 13 before it reads data. score writes a
// scores table of record; run writes a replay table and a record of its totals. Two --scores
// tables give PROD, the float32 product of their outputs (D051).
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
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
		return errors.New("expected a mode: score or run")
	}
	switch args[0] {
	case "score":
		return scoreMode(args[1:])
	case "run":
		return runMode(args[1:])
	}
	return fmt.Errorf("mode %q: expected score or run", args[0])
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
	rowsDir := fs.String("rows", "", "rows table")
	graph := fs.String("graph", "", "ONNX graph")
	out := fs.String("out", "", "scores table to write")
	if err := required(fs, args, "library", "rows", "graph", "out"); err != nil {
		return err
	}
	v, err := checkVersions(*library)
	if err != nil {
		return err
	}
	rows, err := pacing.ReadRows(*rowsDir)
	if err != nil {
		return err
	}
	graphSHA, err := fileSHA256(*graph)
	if err != nil {
		return err
	}
	names, err := graphOutputs(*graph)
	if err != nil {
		return err
	}
	outputs, err := score(*graph, names, rows.X)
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
	output := fs.String("output", "", "output of the scores tables that bids: p or pctcvr")
	planDir := fs.String("plan", "", "plan table")
	configPath := fs.String("config", "", "config/pacing.json")
	pacerName := fs.String("pacer", "", "none, pid or dual")
	index := fs.String("index", "", "configuration index; 0 for none")
	share := fs.String("r", "", "budget as a share of logged spend: 0.25 or 0.5")
	model := fs.String("model", "", "model name")
	seed := fs.String("seed", "", "seed of the model's fit; none for LR, which has one fit")
	commit := fs.String("commit", "", "commit of the code")
	out := fs.String("out", "", "replay table to write")
	record := fs.String("record", "", "record of the totals to write")
	if err := required(fs, args, "library", "rows", "scores", "output", "plan", "config", "pacer",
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
	var seedValue any
	if *seed != "" {
		s, err := strconv.Atoi(*seed)
		if err != nil || s < 0 {
			return fmt.Errorf("--seed %q: expected a whole number", *seed)
		}
		seedValue = s
	}
	if len(scoreDirs) > 2 {
		return fmt.Errorf("--scores given %d times, expected once or twice", len(scoreDirs))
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
	scores, scoreSHAs, err := readScores(scoreDirs, *output, rows.Table.SHA256, len(rows.Timestamp))
	if err != nil {
		return err
	}
	plan, planTable, err := pacing.ReadPlan(*planDir)
	if err != nil {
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

// readScores reads the bidding output of each scores table, which must have been scored from the
// rows table, and returns the scores as float64: the one table's, or the float32 product of the
// two tables' (PROD, D051).
func readScores(dirs []string, output, rowsSHA string, n int) ([]float64, []string, error) {
	var columns [][]float32
	var shas []string
	for _, dir := range dirs {
		t, err := pacing.ReadTable(dir, "scores")
		if err != nil {
			return nil, nil, err
		}
		if t.Header.Meta["rows"] != rowsSHA {
			return nil, nil, fmt.Errorf("%s: scored from rows table %v, expected %s", dir, t.Header.Meta["rows"], rowsSHA)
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

func fileSHA256(path string) (string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}
