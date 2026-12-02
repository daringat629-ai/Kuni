// Package router picks a model for each request. Every role ("reply", "light", "embed") has a chain of
// provider+model targets. A failing target is switched off for a while (circuit breaker) and the request
// goes to the next one, so one dead provider never stops the persona. Spend is counted in dollars and a
// daily budget stops requests before money runs away.
package router

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"sort"
	"sync"
	"time"

	"nova/internal/config"
	"nova/internal/llm"
)

// Backend is what a provider can do. *llm.Client implements it; tests use fakes.
type Backend interface {
	Chat(ctx context.Context, req llm.Request, onDelta func(string)) (llm.Response, error)
	Embed(ctx context.Context, model string, inputs []string) ([][]float64, llm.Usage, error)
}

// ErrBudget is returned when today's budget is spent.
var ErrBudget = errors.New("router: daily budget spent")

// ErrNoTarget is returned when every target of a role is switched off or failed.
var ErrNoTarget = errors.New("router: no target available")

type target struct {
	provider string
	model    string
	backend  Backend
	prices   [2]float64

	mu        sync.Mutex
	fails     int // consecutive failures
	openUntil time.Time
	ok, bad   int
	latency   time.Duration // moving average
}

func (t *target) key() string { return t.provider + "/" + t.model }

func (t *target) available(now time.Time) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	return now.After(t.openUntil)
}

func (t *target) success(d time.Duration) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.fails = 0
	t.ok++
	if t.latency == 0 {
		t.latency = d
	} else {
		t.latency = (t.latency*4 + d) / 5
	}
}

func (t *target) failure(now time.Time, retryAfter time.Duration) time.Duration {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.fails++
	t.bad++
	// 1 failure: 15s, then 30s, 60s ... up to 10 min; a provider's Retry-After wins if longer.
	cool := 15 * time.Second << min(t.fails-1, 6)
	if cool > 10*time.Minute {
		cool = 10 * time.Minute
	}
	if retryAfter > cool {
		cool = retryAfter
	}
	t.openUntil = now.Add(cool)
	return cool
}

type Router struct {
	chains map[string][]*target
	now    func() time.Time
	log    *slog.Logger

	mu       sync.Mutex
	day      string
	spentUSD float64
	budget   float64
	tokensIn int
	tokOut   int
	cached   int
}

// New builds the router from config. backends maps provider name to its client.
func New(cfg config.Config, backends map[string]Backend, log *slog.Logger) (*Router, error) {
	if log == nil {
		log = slog.Default()
	}
	prov := map[string]config.Provider{}
	for _, p := range cfg.Providers {
		prov[p.Name] = p
	}
	r := &Router{chains: map[string][]*target{}, now: time.Now, log: log, budget: cfg.DailyBudgetUSD}
	for role, ts := range cfg.Roles {
		for _, t := range ts {
			b, ok := backends[t.Provider]
			if !ok {
				return nil, fmt.Errorf("router: no backend for provider %q", t.Provider)
			}
			p := prov[t.Provider]
			price, ok := p.Prices[t.Model]
			if !ok {
				price = p.Prices["*"]
			}
			r.chains[role] = append(r.chains[role], &target{provider: t.Provider, model: t.Model, backend: b, prices: price})
		}
	}
	return r, nil
}

// SetClock replaces time.Now (tests).
func (r *Router) SetClock(f func() time.Time) { r.now = f }

func (r *Router) checkBudget() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	today := r.now().Format("2006-01-02")
	if today != r.day {
		r.day, r.spentUSD = today, 0
	}
	if r.budget > 0 && r.spentUSD >= r.budget {
		return ErrBudget
	}
	return nil
}

func (r *Router) charge(t *target, u llm.Usage) float64 {
	cost := (float64(u.PromptTokens-u.CachedTokens)*t.prices[0] + float64(u.CachedTokens)*t.prices[0]/2 +
		float64(u.CompletionTokens)*t.prices[1]) / 1e6
	r.mu.Lock()
	r.spentUSD += cost
	r.tokensIn += u.PromptTokens
	r.tokOut += u.CompletionTokens
	r.cached += u.CachedTokens
	r.mu.Unlock()
	return cost
}

// Result says which target answered and what it cost.
type Result struct {
	llm.Response
	Target   string
	CostUSD  float64
	Latency  time.Duration
	Attempts []string // targets tried before the one that answered, with their errors
}

// Chat sends req to the first healthy target of role, falling through the chain on failure.
// Streaming deltas are only forwarded from the attempt that is running; a failed half-stream is
// not repeated to the user because onDelta is wrapped per attempt by the caller if needed.
func (r *Router) Chat(ctx context.Context, role string, req llm.Request, onDelta func(string)) (Result, error) {
	if err := r.checkBudget(); err != nil {
		return Result{}, err
	}
	chain := r.chains[role]
	if len(chain) == 0 {
		return Result{}, fmt.Errorf("router: unknown role %q", role)
	}
	var res Result
	var last error
	for _, t := range r.order(chain) {
		if ctx.Err() != nil {
			return res, ctx.Err()
		}
		req.Model = t.model
		start := r.now()
		resp, err := t.backend.Chat(ctx, req, onDelta)
		d := r.now().Sub(start)
		if err != nil {
			last = err
			res.Attempts = append(res.Attempts, t.key()+": "+err.Error())
			if ctx.Err() != nil {
				return res, ctx.Err()
			}
			if !llm.Permanent(err) {
				var ae *llm.APIError
				var ra time.Duration
				if errors.As(err, &ae) {
					ra = ae.RetryAfter
				}
				cool := t.failure(r.now(), ra)
				r.log.Warn("llm target failed, switching", "role", role, "target", t.key(), "cooldown", cool, "err", err)
			} else {
				r.log.Warn("llm target rejected request", "role", role, "target", t.key(), "err", err)
			}
			continue
		}
		t.success(d)
		res.Response, res.Target, res.Latency = resp, t.key(), d
		res.CostUSD = r.charge(t, resp.Usage)
		return res, nil
	}
	if last == nil {
		last = ErrNoTarget
	}
	return res, fmt.Errorf("%w: %v", ErrNoTarget, last)
}

// order returns healthy targets first in configured order, then (as last resort) switched-off ones
// whose cooldown ends soonest: a whole chain being "off" should not mean the persona goes silent.
func (r *Router) order(chain []*target) []*target {
	now := r.now()
	var up, down []*target
	for _, t := range chain {
		if t.available(now) {
			up = append(up, t)
		} else {
			down = append(down, t)
		}
	}
	sort.SliceStable(down, func(i, j int) bool {
		down[i].mu.Lock()
		a := down[i].openUntil
		down[i].mu.Unlock()
		down[j].mu.Lock()
		b := down[j].openUntil
		down[j].mu.Unlock()
		return a.Before(b)
	})
	if len(up) == 0 && len(down) > 0 {
		return down[:1]
	}
	return up
}

// Embed returns vectors from the first healthy "embed" target.
func (r *Router) Embed(ctx context.Context, inputs []string) ([][]float64, error) {
	if err := r.checkBudget(); err != nil {
		return nil, err
	}
	chain := r.chains["embed"]
	if len(chain) == 0 {
		return nil, ErrNoTarget
	}
	var last error = ErrNoTarget
	for _, t := range r.order(chain) {
		start := r.now()
		vecs, u, err := t.backend.Embed(ctx, t.model, inputs)
		if err != nil {
			last = err
			if !llm.Permanent(err) {
				t.failure(r.now(), 0)
			}
			continue
		}
		t.success(r.now().Sub(start))
		r.charge(t, u)
		return vecs, nil
	}
	return nil, last
}

// HasRole reports whether role has any target.
func (r *Router) HasRole(role string) bool { return len(r.chains[role]) > 0 }

// TargetStat is one line of Stats.
type TargetStat struct {
	Role, Target string
	OK, Failed   int
	AvgLatency   time.Duration
	Down         bool
}

type Stats struct {
	Day          string
	SpentUSD     float64
	BudgetUSD    float64
	TokensIn     int
	TokensOut    int
	CachedTokens int
	Targets      []TargetStat
}

func (r *Router) Stats() Stats {
	r.mu.Lock()
	s := Stats{Day: r.day, SpentUSD: r.spentUSD, BudgetUSD: r.budget, TokensIn: r.tokensIn, TokensOut: r.tokOut, CachedTokens: r.cached}
	r.mu.Unlock()
	now := r.now()
	roles := make([]string, 0, len(r.chains))
	for role := range r.chains {
		roles = append(roles, role)
	}
	sort.Strings(roles)
	for _, role := range roles {
		for _, t := range r.chains[role] {
			t.mu.Lock()
			s.Targets = append(s.Targets, TargetStat{Role: role, Target: t.key(), OK: t.ok, Failed: t.bad, AvgLatency: t.latency, Down: now.Before(t.openUntil)})
			t.mu.Unlock()
		}
	}
	return s
}
