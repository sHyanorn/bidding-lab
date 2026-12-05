package pacing

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
)

// Plan holds the plan shares of D052 over S slices: for each campaign with positive plan spend,
// in ascending order, w and W in rows of S; and the defaults for every other campaign.
type Plan struct {
	Slices            int
	Campaign          []int64
	Share             []float64 // w, [K, S]
	Cumulative        []float64 // W, [K, S]
	DefaultShare      []float64 // default_w, [S]
	DefaultCumulative []float64 // default_W, [S]
	index             map[int64]int
}

// NewPlan checks the shapes and the campaign order and indexes the campaigns. share and
// cumulative are w and W, [K, S] row-major.
func NewPlan(campaign []int64, share, cumulative, defaultShare, defaultCumulative []float64) (*Plan, error) {
	s := len(defaultShare)
	if s == 0 || daySeconds%s != 0 {
		return nil, fmt.Errorf("plan: %d slices, expected a divisor of %d", s, daySeconds)
	}
	k := len(campaign)
	if len(defaultCumulative) != s || len(share) != k*s || len(cumulative) != k*s {
		return nil, fmt.Errorf("plan: w %d, W %d, default_W %d values for %d campaigns and %d slices",
			len(share), len(cumulative), len(defaultCumulative), k, s)
	}
	p := &Plan{s, campaign, share, cumulative, defaultShare, defaultCumulative, make(map[int64]int, k)}
	for i, c := range campaign {
		if i > 0 && c <= campaign[i-1] {
			return nil, fmt.Errorf("plan: campaign %d after %d, expected ascending", c, campaign[i-1])
		}
		p.index[c] = i
	}
	return p, nil
}

// Shares returns w and W of a campaign, the defaults if it has no plan spend.
func (p *Plan) Shares(campaign int64) (share, cumulative []float64) {
	i, ok := p.index[campaign]
	if !ok {
		return p.DefaultShare, p.DefaultCumulative
	}
	return p.Share[i*p.Slices : (i+1)*p.Slices], p.Cumulative[i*p.Slices : (i+1)*p.Slices]
}

// ReadPlan reads a plan table.
func ReadPlan(dir string) (*Plan, *Table, error) {
	t, err := ReadTable(dir, "plan")
	if err != nil {
		return nil, nil, err
	}
	if _, err := t.Expect("campaign int64 K", "w float64 K,S", "W float64 K,S",
		"default_w float64 S", "default_W float64 S"); err != nil {
		return nil, nil, err
	}
	campaign, err := Values[int64](t, "campaign")
	if err != nil {
		return nil, nil, err
	}
	var cols [4][]float64
	for i, name := range []string{"w", "W", "default_w", "default_W"} {
		if cols[i], err = Values[float64](t, name); err != nil {
			return nil, nil, err
		}
	}
	p, err := NewPlan(campaign, cols[0], cols[1], cols[2], cols[3])
	return p, t, err
}

// RowsTable is a rows table: the columns the replay reads, and x, int64 [n, 11] row-major.
type RowsTable struct {
	Rows
	X     []int64
	Table *Table
}

// Fields is the number of columns of x, features.FIELDS.
const Fields = 11

// ReadRows reads a rows table.
func ReadRows(dir string) (*RowsTable, error) {
	t, err := ReadTable(dir, "rows")
	if err != nil {
		return nil, err
	}
	if _, err := t.Expect("x int64 n,11", "timestamp int64 n", "campaign int64 n",
		"cost float64 n", "cpo float64 n", "y int8 n"); err != nil {
		return nil, err
	}
	r := &RowsTable{Table: t}
	if r.X, err = Values[int64](t, "x"); err != nil {
		return nil, err
	}
	if r.Timestamp, err = Values[int64](t, "timestamp"); err != nil {
		return nil, err
	}
	if r.Campaign, err = Values[int64](t, "campaign"); err != nil {
		return nil, err
	}
	if r.Cost, err = Values[float64](t, "cost"); err != nil {
		return nil, err
	}
	if r.Cpo, err = Values[float64](t, "cpo"); err != nil {
		return nil, err
	}
	if r.Y, err = Values[int8](t, "y"); err != nil {
		return nil, err
	}
	return r, nil
}

// Config is config/pacing.json (D052).
type Config struct {
	YBar   float64 `json:"y_bar"`
	PhiLow float64 `json:"phi_low"`
	MuHigh float64 `json:"mu_high"`
	PID    []struct {
		Index int     `json:"index"`
		KP    float64 `json:"k_p"`
		KI    float64 `json:"k_i"`
		KD    float64 `json:"k_d"`
	} `json:"pid"`
	Dual []struct {
		Index   int     `json:"index"`
		Epsilon float64 `json:"epsilon"`
	} `json:"dual"`
	SHA256 string `json:"-"`
}

// Configurations is the number of pid and of dual configurations (METHODS 10).
const Configurations = 24

// ReadConfig reads the configuration file. encoding/json rounds each decimal to the nearest
// float64, as Python's json does, so both languages hold the same bits (D052).
func ReadConfig(path string) (*Config, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c Config
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&c); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if len(c.PID) != Configurations || len(c.Dual) != Configurations {
		return nil, fmt.Errorf("%s: %d pid and %d dual configurations, expected %d each", path, len(c.PID), len(c.Dual), Configurations)
	}
	for i := range Configurations {
		if c.PID[i].Index != i || c.Dual[i].Index != i {
			return nil, fmt.Errorf("%s: configuration %d has index %d (pid) and %d (dual)", path, i, c.PID[i].Index, c.Dual[i].Index)
		}
	}
	if !(c.YBar > 0 && c.YBar < 1) || !(c.PhiLow < 0) || c.MuHigh != 99 {
		return nil, fmt.Errorf("%s: y_bar %v, phi_low %v, mu_high %v, expected 0 < y_bar < 1, phi_low < 0, mu_high 99", path, c.YBar, c.PhiLow, c.MuHigh)
	}
	sum := sha256.Sum256(raw)
	c.SHA256 = hex.EncodeToString(sum[:])
	return &c, nil
}

// Pacer returns configuration index of kind; none has the one index 0 (D054).
func (c *Config) Pacer(kind Kind, index int) (Pacer, error) {
	switch {
	case kind == None && index == 0:
		return Pacer{Kind: None}, nil
	case kind == PID && index >= 0 && index < Configurations:
		p := c.PID[index]
		return Pacer{Kind: PID, KP: p.KP, KI: p.KI, KD: p.KD}, nil
	case kind == Dual && index >= 0 && index < Configurations:
		return Pacer{Kind: Dual, Epsilon: c.Dual[index].Epsilon}, nil
	}
	return Pacer{}, fmt.Errorf("pacer %s has no configuration %d", kind, index)
}

// WriteReplay writes the replay table of one run (D057): a row per campaign-day in scope, with
// phi and multiplier for pid and mu for dual, each per slice at its start.
func WriteReplay(dir string, days []CampaignDay, kind Kind, slices int, meta map[string]any) (string, error) {
	m := int64(len(days))
	s := int64(slices)
	ints := map[string][]int64{}
	floats := map[string][]float64{}
	binding := make([]uint8, 0, m)
	won := make([]uint8, 0, 32*m)
	for _, d := range days {
		ints["day"] = append(ints["day"], d.Day)
		ints["campaign"] = append(ints["campaign"], d.Campaign)
		ints["rows"] = append(ints["rows"], d.Rows)
		ints["wins"] = append(ints["wins"], d.Wins)
		floats["budget"] = append(floats["budget"], d.Budget)
		floats["utility"] = append(floats["utility"], d.Utility)
		floats["value"] = append(floats["value"], d.Value)
		floats["spend"] = append(floats["spend"], d.Spend)
		floats["tau"] = append(floats["tau"], d.Tau)
		floats["phi"] = append(floats["phi"], d.Phi...)
		floats["multiplier"] = append(floats["multiplier"], d.Multiplier...)
		floats["mu"] = append(floats["mu"], d.Mu...)
		var b uint8
		if d.Binding {
			b = 1
		}
		binding = append(binding, b)
		won = append(won, d.WonSHA256[:]...)
	}
	cols := []OutColumn{}
	for _, name := range []string{"day", "campaign", "rows", "wins"} {
		cols = append(cols, OutColumn{name, []int64{m}, ints[name]})
	}
	for _, name := range []string{"budget", "utility", "value", "spend", "tau"} {
		cols = append(cols, OutColumn{name, []int64{m}, floats[name]})
	}
	cols = append(cols, OutColumn{"binding", []int64{m}, binding}, OutColumn{"won_sha256", []int64{m, 32}, won})
	var perSlice []string
	switch kind {
	case None:
	case PID:
		perSlice = []string{"phi", "multiplier"}
	case Dual:
		perSlice = []string{"mu"}
	}
	for _, name := range perSlice {
		cols = append(cols, OutColumn{name, []int64{m, s}, floats[name]})
	}
	return WriteTable(dir, "replay", cols, meta)
}
