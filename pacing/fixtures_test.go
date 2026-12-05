package pacing

import (
	"bytes"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// fixture is one known-answer case of D058 in testdata/pacing, read by pytest as well.
type fixture struct {
	About   string  `json:"about"`
	Slices  int     `json:"slices"`
	MinRows int     `json:"min_rows"`
	YBar    float64 `json:"y_bar"`
	PhiLow  float64 `json:"phi_low"`
	MuHigh  float64 `json:"mu_high"`
	Plan    struct {
		Campaign          []int64     `json:"campaign"`
		Share             [][]float64 `json:"w"`
		Cumulative        [][]float64 `json:"W"`
		DefaultShare      []float64   `json:"default_w"`
		DefaultCumulative []float64   `json:"default_W"`
	} `json:"plan"`
	Rows struct {
		Timestamp []int64   `json:"timestamp"`
		Campaign  []int64   `json:"campaign"`
		Cost      []float64 `json:"cost"`
		Cpo       []float64 `json:"cpo"`
		Y         []int8    `json:"y"`
		P         []float64 `json:"p"`
	} `json:"rows"`
	Runs []fixtureRun `json:"runs"`
}

type fixtureRun struct {
	Pacer   string   `json:"pacer"`
	KP      *float64 `json:"k_p"`
	KI      *float64 `json:"k_i"`
	KD      *float64 `json:"k_d"`
	Epsilon *float64 `json:"epsilon"`
	R       float64  `json:"r"`
	Expect  struct {
		CampaignDays []expectDay `json:"campaign_days"`
		Totals       struct {
			CampaignDays int64   `json:"campaign_days"`
			Binding      int64   `json:"binding"`
			Wins         int64   `json:"wins"`
			Utility      float64 `json:"utility"`
			Value        float64 `json:"value"`
			Spend        float64 `json:"spend"`
		} `json:"totals"`
	} `json:"expect"`
	Tolerance map[string]float64 `json:"tolerance"`
}

type expectDay struct {
	Day      int64     `json:"day"`
	Campaign int64     `json:"campaign"`
	Rows     int64     `json:"rows"`
	Budget   float64   `json:"budget"`
	Wins     int64     `json:"wins"`
	WonRows  []int64   `json:"won_rows"`
	Utility  float64   `json:"utility"`
	Value    float64   `json:"value"`
	Spend    float64   `json:"spend"`
	Tau      float64   `json:"tau"`
	Binding  bool      `json:"binding"`
	Phi      []float64 `json:"phi"`
	Mu       []float64 `json:"mu"`
}

func readFixtures(t *testing.T) map[string]fixture {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join("..", "testdata", "pacing", "*.json"))
	if err != nil || len(paths) == 0 {
		t.Fatalf("no fixtures in testdata/pacing (%v)", err)
	}
	out := map[string]fixture{}
	for _, path := range paths {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var f fixture
		dec := json.NewDecoder(bytes.NewReader(raw))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&f); err != nil {
			t.Fatalf("%s: %v", path, err)
		}
		out[filepath.Base(path)] = f
	}
	return out
}

func flat(rows [][]float64) []float64 {
	var out []float64
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

func value(p *float64) float64 {
	if p == nil {
		return 0
	}
	return *p
}

// check runs every run of the case and returns each difference from its expected values.
func (f fixture) check() ([]string, error) {
	plan, err := NewPlan(f.Plan.Campaign, flat(f.Plan.Share), flat(f.Plan.Cumulative), f.Plan.DefaultShare, f.Plan.DefaultCumulative)
	if err != nil {
		return nil, err
	}
	if plan.Slices != f.Slices {
		return nil, fmt.Errorf("plan of %d slices, case of %d", plan.Slices, f.Slices)
	}
	for i, p := range f.Rows.P {
		if float64(float32(p)) != p {
			return nil, fmt.Errorf("p[%d] = %v is not a float32", i, p)
		}
	}
	rows := Rows{f.Rows.Timestamp, f.Rows.Campaign, f.Rows.Cost, f.Rows.Cpo, f.Rows.Y}
	var diffs []string
	for i, run := range f.Runs {
		kind, err := ParseKind(run.Pacer)
		if err != nil {
			return nil, err
		}
		pacer := Pacer{kind, value(run.KP), value(run.KI), value(run.KD), value(run.Epsilon)}
		s := Settings{R: run.R, YBar: f.YBar, PhiLow: f.PhiLow, MuHigh: f.MuHigh, MinRows: f.MinRows}
		days, totals, err := Run(rows, f.Rows.P, plan, pacer, s)
		if err != nil {
			return nil, err
		}
		diff := func(field string, got, want any) {
			diffs = append(diffs, fmt.Sprintf("run %d (%s r %v): %s %v, expected %v", i, run.Pacer, run.R, field, got, want))
		}
		number := func(field string, got, want float64) {
			if bound, ok := run.Tolerance[field]; ok {
				if !(math.Abs(got-want) <= bound) {
					diff(field, got, want)
				}
				return
			}
			if math.Float64bits(got) != math.Float64bits(want) {
				diff(field, got, want)
			}
		}
		series := func(field string, got, want []float64) {
			if want == nil {
				return
			}
			if len(got) != len(want) {
				diff(field, got, want)
				return
			}
			for h := range want {
				number(fmt.Sprintf("%s[%d]", field, h), got[h], want[h])
			}
		}
		want := run.Expect.CampaignDays
		if len(days) != len(want) {
			diff("campaign-days", len(days), len(want))
		}
		for j := range min(len(days), len(want)) {
			g, w := days[j], want[j]
			at := fmt.Sprintf("day %d campaign %d: ", w.Day, w.Campaign)
			if g.Day != w.Day || g.Campaign != w.Campaign || g.Rows != w.Rows || g.Wins != w.Wins || g.Binding != w.Binding {
				diff(at+"day, campaign, rows, wins, binding",
					[]any{g.Day, g.Campaign, g.Rows, g.Wins, g.Binding}, []any{w.Day, w.Campaign, w.Rows, w.Wins, w.Binding})
			}
			if !slices.Equal(g.WonRows, w.WonRows) {
				diff(at+"won rows", g.WonRows, w.WonRows)
			}
			if g.WonSHA256 != WonSHA256(w.WonRows) {
				diff(at+"won SHA-256", g.WonSHA256, WonSHA256(w.WonRows))
			}
			number(at+"budget", g.Budget, w.Budget)
			number(at+"utility", g.Utility, w.Utility)
			number(at+"value", g.Value, w.Value)
			number(at+"spend", g.Spend, w.Spend)
			number(at+"tau", g.Tau, w.Tau)
			series(at+"phi", g.Phi, w.Phi)
			series(at+"mu", g.Mu, w.Mu)
		}
		et := run.Expect.Totals
		if totals.CampaignDays != et.CampaignDays || totals.Binding != et.Binding || totals.Wins != et.Wins {
			diff("totals of campaign-days, binding, wins",
				[]int64{totals.CampaignDays, totals.Binding, totals.Wins}, []int64{et.CampaignDays, et.Binding, et.Wins})
		}
		number("total utility", totals.Utility, et.Utility)
		number("total value", totals.Value, et.Value)
		number("total spend", totals.Spend, et.Spend)
	}
	return diffs, nil
}

func TestFixtures(t *testing.T) {
	for name, f := range readFixtures(t) {
		t.Run(name, func(t *testing.T) {
			diffs, err := f.check()
			if err != nil {
				t.Fatal(err)
			}
			for _, d := range diffs {
				t.Error(d)
			}
		})
	}
}

// TestFixturesFollowTheRegistration checks D058's rules on the cases: the registered minimum of
// 200 rows is the code's and one case's, every case's φ_low and μ_high are the configuration
// file's, a run names exactly its pacer's parameters, φ is given for pid only and μ for dual only,
// and tolerances name only values that pass through exp, which no expected value does.
func TestFixturesFollowTheRegistration(t *testing.T) {
	if MinRows != 200 {
		t.Fatalf("MinRows %d, expected 200 (METHODS 9)", MinRows)
	}
	config, err := ReadConfig(filepath.Join("..", "config", "pacing.json"))
	if err != nil {
		t.Fatal(err)
	}
	registered := false
	for name, f := range readFixtures(t) {
		registered = registered || f.MinRows == MinRows
		if math.Float64bits(f.PhiLow) != math.Float64bits(config.PhiLow) || f.MuHigh != config.MuHigh {
			t.Errorf("%s: phi_low %v and mu_high %v, config has %v and %v", name, f.PhiLow, f.MuHigh, config.PhiLow, config.MuHigh)
		}
		for i, run := range f.Runs {
			pid := run.Pacer == "pid"
			dual := run.Pacer == "dual"
			if (run.KP != nil) != pid || (run.KI != nil) != pid || (run.KD != nil) != pid || (run.Epsilon != nil) != dual {
				t.Errorf("%s run %d: parameters of another pacer than %s", name, i, run.Pacer)
			}
			for _, d := range run.Expect.CampaignDays {
				if (d.Phi != nil) != pid || (d.Mu != nil) != dual {
					t.Errorf("%s run %d: phi or mu given for %s", name, i, run.Pacer)
				}
			}
			if len(run.Tolerance) != 0 {
				t.Errorf("%s run %d: tolerance %v on values that do not pass through exp", name, i, run.Tolerance)
			}
		}
	}
	if !registered {
		t.Errorf("no case runs at the registered %d rows", MinRows)
	}
}

// TestBrokenVariantsFail runs each deliberately broken replay over every case and requires the
// case written for that property to fail (SPEC 5).
func TestBrokenVariantsFail(t *testing.T) {
	fixtures := readFixtures(t)
	variants := []struct {
		name   string
		broken variant
		caught string // the case that must fail
	}{
		{"updates at the start of the hour", variant{updateAtStart: true}, "pid-kp.json"},
		{"pid's error from the hour's share", variant{pidShare: true}, "pid-kp.json"},
		{"the cap after the win test", variant{capAfterWin: true}, "none-budget.json"},
		{"no cap", variant{noCap: true}, "none-budget.json"},
		{"dual's error from the cumulative share", variant{dualCumulative: true}, "dual.json"},
		{"tau at 1.0 B", variant{tauFull: true}, "tau-binding.json"},
		{"calibration over rows in scope only", variant{calibrateInScope: true}, "calibration.json"},
	}
	defer func() { broken = variant{} }()
	for _, v := range variants {
		broken = v.broken
		var failing []string
		for _, name := range slices.Sorted(maps.Keys(fixtures)) {
			diffs, err := fixtures[name].check()
			if err != nil || len(diffs) > 0 {
				failing = append(failing, name)
			}
			if name == v.caught && len(diffs) > 0 {
				t.Logf("%s: %s fails: %s", v.name, name, diffs[0])
			}
		}
		if !slices.Contains(failing, v.caught) {
			t.Errorf("%s: %s passes; failing cases %v", v.name, v.caught, failing)
		}
	}
	broken = variant{}
	for name, f := range fixtures {
		if diffs, err := f.check(); err != nil || len(diffs) > 0 {
			t.Errorf("%s fails after the variants are reset: %v %v", name, err, diffs)
		}
	}
}
