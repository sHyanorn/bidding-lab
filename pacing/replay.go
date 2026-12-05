// Package pacing replays bids on logged auctions under daily campaign budgets with the pacers of
// METHODS 10, in the order of float64 operations that D051 fixes, so that its results equal the
// Python reference replay's bit for bit. It uses the standard library only.
package pacing

import (
	"cmp"
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"slices"
)

// MinRows is the smallest campaign-day in scope (METHODS 9).
const MinRows = 200

const daySeconds = 86400

// Kind names a pacer of METHODS 10.
type Kind int

const (
	None Kind = iota
	PID
	Dual
)

var kindNames = [...]string{None: "none", PID: "pid", Dual: "dual"}

func (k Kind) String() string { return kindNames[k] }

// ParseKind returns the pacer named s.
func ParseKind(s string) (Kind, error) {
	for k, name := range kindNames {
		if name == s {
			return Kind(k), nil
		}
	}
	return None, fmt.Errorf("pacer %q: expected none, pid or dual", s)
}

// Pacer is one configuration: K_P, K_I and K_D for pid, ε for dual.
type Pacer struct {
	Kind       Kind
	KP, KI, KD float64
	Epsilon    float64
}

// Settings are the numbers of a run that are not the pacer's.
type Settings struct {
	R       float64 // budget share of logged spend, METHODS 9
	YBar    float64 // calibration target, METHODS 7
	PhiLow  float64 // -ln 100
	MuHigh  float64 // 99
	MinRows int
}

// Rows are the columns of a rows table that the replay reads, in file order.
type Rows struct {
	Timestamp []int64
	Campaign  []int64
	Cost      []float64
	Cpo       []float64
	Y         []int8
}

// CampaignDay is the result of one campaign-day in scope. Phi and Mu hold the state at the start
// of each slice for every pacer; Multiplier, exp(φ) at the start of each slice, for pid only.
type CampaignDay struct {
	Day, Campaign int64
	Rows          int64
	Budget        float64
	Wins          int64
	WonRows       []int64
	WonSHA256     [32]byte
	Utility       float64
	Value         float64
	Spend         float64
	Tau           float64
	Binding       bool
	Phi           []float64
	Multiplier    []float64
	Mu            []float64
}

// Totals are sums over the campaign-days in scope in ascending (day, campaign) order.
type Totals struct {
	CampaignDays int64
	Binding      int64
	Wins         int64
	Utility      float64
	Value        float64
	Spend        float64
}

// variant is the zero value in every build. Tests set one field to run a deliberately broken
// replay that a known-answer case must catch (SPEC 5).
type variant struct {
	updateAtStart    bool // controllers updated at the start of a slice, not at its end
	pidShare         bool // pid's error from w, not W
	capAfterWin      bool // won when the uncapped bid beats the price and R covers it
	noCap            bool // no cap at the remaining budget
	dualCumulative   bool // dual's error from W, not w
	tauFull          bool // τ when spend reaches B, not 0.99 B
	calibrateInScope bool // the day's mean score over rows in scope only
}

var broken variant

type campaignDay struct {
	day, campaign int64
	rows          []int // positions in file order
	spend         float64
	inScope       bool
}

// Run calibrates the scores per day, replays every campaign-day in scope with the pacer and
// returns their results in (day, campaign) order with the totals. scores holds one float32 score
// per row, converted to float64.
func Run(rows Rows, scores []float64, plan *Plan, pacer Pacer, s Settings) ([]CampaignDay, Totals, error) {
	if err := rows.check(len(scores)); err != nil {
		return nil, Totals{}, err
	}
	if s.R <= 0 || s.MinRows < 1 {
		return nil, Totals{}, fmt.Errorf("settings: r %v and min rows %d must be positive", s.R, s.MinRows)
	}
	days := campaignDays(rows, s.MinRows)
	pCal, err := calibrate(rows.Timestamp, scores, s.YBar, days)
	if err != nil {
		return nil, Totals{}, err
	}
	var results []CampaignDay
	var t Totals
	for _, cd := range days {
		if !cd.inScope {
			continue
		}
		share, cumulative := plan.Shares(cd.campaign)
		r := replayDay(rows, pCal, cd, share, cumulative, pacer, s)
		results = append(results, r)
		t.CampaignDays++
		if r.Binding {
			t.Binding++
		}
		t.Wins += r.Wins
		t.Utility += r.Utility
		t.Value += r.Value
		t.Spend += r.Spend
	}
	return results, t, nil
}

func (r Rows) check(scores int) error {
	n := len(r.Timestamp)
	if len(r.Campaign) != n || len(r.Cost) != n || len(r.Cpo) != n || len(r.Y) != n || scores != n {
		return fmt.Errorf("rows: columns of %d, %d, %d, %d, %d rows and %d scores, expected all equal",
			n, len(r.Campaign), len(r.Cost), len(r.Cpo), len(r.Y), scores)
	}
	for i := range n {
		if r.Timestamp[i] < 0 {
			return fmt.Errorf("row %d: timestamp %d, expected at least 0", i, r.Timestamp[i])
		}
		if r.Y[i] != 0 && r.Y[i] != 1 {
			return fmt.Errorf("row %d: y %d, expected 0 or 1", i, r.Y[i])
		}
	}
	return nil
}

// campaignDays groups the rows by (day, campaign) in ascending order, each group's rows in file
// order, with its logged spend S_cd as a row-order sum and whether it is in scope (METHODS 9).
func campaignDays(rows Rows, minRows int) []campaignDay {
	type key struct{ day, campaign int64 }
	groups := map[key][]int{}
	for i, ts := range rows.Timestamp {
		k := key{ts / daySeconds, rows.Campaign[i]}
		groups[k] = append(groups[k], i)
	}
	days := make([]campaignDay, 0, len(groups))
	for k, idx := range groups {
		spend := 0.0
		for _, i := range idx {
			spend += rows.Cost[i]
		}
		days = append(days, campaignDay{k.day, k.campaign, idx, spend, len(idx) >= minRows && spend > 0})
	}
	slices.SortFunc(days, func(a, b campaignDay) int {
		return cmp.Or(cmp.Compare(a.day, b.day), cmp.Compare(a.campaign, b.campaign))
	})
	return days
}

// calibrate returns p_cal = (p * ȳ) / m_d, m_d the row-order mean score of day d over all of
// its rows (METHODS 7).
func calibrate(timestamps []int64, scores []float64, yBar float64, days []campaignDay) ([]float64, error) {
	use := make([]bool, len(scores))
	for _, cd := range days {
		if cd.inScope || !broken.calibrateInScope {
			for _, i := range cd.rows {
				use[i] = true
			}
		}
	}
	sum := map[int64]float64{}
	count := map[int64]int64{}
	for i, p := range scores {
		if use[i] {
			d := timestamps[i] / daySeconds
			sum[d] += p
			count[d]++
		}
	}
	mean := map[int64]float64{}
	for d, s := range sum {
		m := s / float64(count[d])
		if !(m > 0) || math.IsInf(m, 1) {
			return nil, fmt.Errorf("day %d: mean score %v, expected positive and finite", d, m)
		}
		mean[d] = m
	}
	pCal := make([]float64, len(scores))
	for i, p := range scores {
		// A day without a mean occurs only in the broken variant, whose rows outside scope are
		// never replayed.
		if m, ok := mean[timestamps[i]/daySeconds]; ok {
			pCal[i] = float64(p*yBar) / m
		}
	}
	return pCal, nil
}

// replayDay replays one campaign-day as D051 writes it, with the campaign's plan shares w and W.
func replayDay(rows Rows, pCal []float64, cd campaignDay, share, cumulative []float64, pacer Pacer, s Settings) CampaignDay {
	slicesPerDay := len(share)
	width := int64(daySeconds / slicesPerDay)
	order := slices.Clone(cd.rows)
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(rows.Timestamp[a], rows.Timestamp[b]) })

	B := float64(s.R * cd.spend)
	reach := 0.99
	if broken.tauFull {
		reach = 1.0
	}
	threshold := float64(reach * B)
	r := CampaignDay{
		Day: cd.day, Campaign: cd.campaign, Rows: int64(len(cd.rows)), Budget: B, Tau: 1,
		Phi: make([]float64, slicesPerDay), Mu: make([]float64, slicesPerDay),
	}
	if pacer.Kind == PID {
		r.Multiplier = make([]float64, slicesPerDay)
	}
	remaining := B
	var spend, value, utility, z, phi, mu, integral, ePrev, unpaced float64
	multiplier := 1.0
	tauSet := false

	update := func(h int) {
		switch pacer.Kind {
		case None:
		case PID:
			target := cumulative[h]
			if broken.pidShare {
				target = share[h]
			}
			e := target - spend/B
			integral += e
			u := (float64(pacer.KP*e) + float64(pacer.KI*integral)) + float64(pacer.KD*(e-ePrev))
			phi = min(max(u, s.PhiLow), 0)
			ePrev = e
		case Dual:
			target := share[h]
			if broken.dualCumulative {
				target = cumulative[h]
			}
			mu = min(max(mu-float64(pacer.Epsilon*(target-z/B)), 0), s.MuHigh)
		}
		z = 0
	}
	start := func(h int) {
		if broken.updateAtStart {
			update(h)
		}
		r.Phi[h], r.Mu[h] = phi, mu
		if pacer.Kind == PID {
			multiplier = math.Exp(phi)
			r.Multiplier[h] = multiplier
		}
	}
	end := func(h int) {
		if !broken.updateAtStart {
			update(h)
		}
	}

	h := 0
	start(h)
	for _, i := range order {
		ts := rows.Timestamp[i]
		for int(ts%daySeconds/width) > h {
			end(h)
			h++
			start(h)
		}
		c, v, y := rows.Cost[i], rows.Cpo[i], float64(rows.Y[i])
		base := float64(v * pCal[i])
		if base > c {
			unpaced += c
		}
		bid := base
		switch pacer.Kind {
		case None:
		case PID:
			bid = float64(base * multiplier)
		case Dual:
			bid = base / (1 + mu)
		}
		b := min(bid, remaining)
		if broken.noCap {
			b = bid
		}
		won := b > c
		if broken.capAfterWin {
			won = bid > c && c <= remaining
		}
		if !won {
			continue
		}
		remaining -= c
		spend += c
		z += c
		value += float64(y * v)
		utility += (float64(y*v) - c)
		r.Wins++
		r.WonRows = append(r.WonRows, int64(i))
		if !tauSet && spend >= threshold {
			r.Tau = float64(ts%daySeconds) / daySeconds
			tauSet = true
		}
	}
	for h < slicesPerDay-1 {
		end(h)
		h++
		start(h)
	}
	end(h)

	r.Utility, r.Value, r.Spend = utility, value, spend
	r.Binding = unpaced >= B
	r.WonSHA256 = WonSHA256(r.WonRows)
	return r
}

// WonSHA256 is the SHA-256 of the won rows' positions in the rows table, int64 little-endian, in
// replay order (D053).
func WonSHA256(positions []int64) [32]byte {
	buf := make([]byte, 0, 8*len(positions))
	for _, p := range positions {
		buf = binary.LittleEndian.AppendUint64(buf, uint64(p))
	}
	return sha256.Sum256(buf)
}
