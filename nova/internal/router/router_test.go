package router

import (
	"context"
	"errors"
	"testing"
	"time"

	"nova/internal/config"
	"nova/internal/llm"
)

type fake struct {
	calls int
	err   error
	text  string
	usage llm.Usage
}

func (f *fake) Chat(ctx context.Context, req llm.Request, onDelta func(string)) (llm.Response, error) {
	f.calls++
	if f.err != nil {
		return llm.Response{}, f.err
	}
	return llm.Response{Message: llm.Message{Role: "assistant", Content: f.text}, Usage: f.usage}, nil
}

func (f *fake) Embed(ctx context.Context, model string, in []string) ([][]float64, llm.Usage, error) {
	return [][]float64{{1}}, llm.Usage{}, f.err
}

func cfg(budget float64) config.Config {
	return config.Config{
		Providers: []config.Provider{
			{Name: "a", BaseURL: "x", Prices: map[string][2]float64{"*": {1, 2}}},
			{Name: "b", BaseURL: "y"},
		},
		Roles:          map[string][]config.Target{"reply": {{Provider: "a", Model: "m1"}, {Provider: "b", Model: "m2"}}},
		DailyBudgetUSD: budget,
	}
}

func TestFallbackAndCooldown(t *testing.T) {
	a := &fake{err: &llm.APIError{Status: 503}}
	b := &fake{text: "hi"}
	r, err := New(cfg(0), map[string]Backend{"a": a, "b": b}, nil)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 2, 10, 0, 0, 0, time.UTC)
	r.SetClock(func() time.Time { return now })
	res, err := r.Chat(context.Background(), "reply", llm.Request{}, nil)
	if err != nil || res.Message.Content != "hi" || res.Target != "b/m2" || len(res.Attempts) != 1 {
		t.Fatalf("res=%+v err=%v", res, err)
	}
	// a is cooling down: the next request goes straight to b
	if _, err := r.Chat(context.Background(), "reply", llm.Request{}, nil); err != nil {
		t.Fatal(err)
	}
	if a.calls != 1 || b.calls != 2 {
		t.Fatalf("a=%d b=%d, want 1 and 2", a.calls, b.calls)
	}
	// after cooldown a is tried again
	now = now.Add(time.Minute)
	a.err = nil
	a.text = "back"
	res, _ = r.Chat(context.Background(), "reply", llm.Request{}, nil)
	if res.Target != "a/m1" {
		t.Fatalf("after cooldown target=%s", res.Target)
	}
}

func TestAllDownStillTriesOne(t *testing.T) {
	a := &fake{err: &llm.APIError{Status: 500}}
	b := &fake{err: errors.New("net down")}
	r, _ := New(cfg(0), map[string]Backend{"a": a, "b": b}, nil)
	_, err := r.Chat(context.Background(), "reply", llm.Request{}, nil)
	if !errors.Is(err, ErrNoTarget) {
		t.Fatalf("err=%v", err)
	}
	b.err = nil
	b.text = "ok"
	// both cooling down: the one whose cooldown ends first is still tried rather than going silent
	if _, err := r.Chat(context.Background(), "reply", llm.Request{}, nil); err != nil && a.calls+b.calls < 3 {
		t.Fatalf("nothing tried: %v", err)
	}
}

func TestBudget(t *testing.T) {
	a := &fake{text: "x", usage: llm.Usage{PromptTokens: 1_000_000, CompletionTokens: 0}}
	r, _ := New(cfg(0.5), map[string]Backend{"a": a, "b": &fake{}}, nil)
	res, err := r.Chat(context.Background(), "reply", llm.Request{}, nil)
	if err != nil || res.CostUSD != 1 {
		t.Fatalf("cost=%v err=%v", res.CostUSD, err)
	}
	if _, err := r.Chat(context.Background(), "reply", llm.Request{}, nil); !errors.Is(err, ErrBudget) {
		t.Fatalf("want budget error, got %v", err)
	}
}

func TestPermanentDoesNotCoolDown(t *testing.T) {
	a := &fake{err: &llm.APIError{Status: 400}}
	b := &fake{text: "ok"}
	r, _ := New(cfg(0), map[string]Backend{"a": a, "b": b}, nil)
	r.Chat(context.Background(), "reply", llm.Request{}, nil)
	r.Chat(context.Background(), "reply", llm.Request{}, nil)
	if a.calls != 2 {
		t.Fatalf("a should stay in rotation after a 400, calls=%d", a.calls)
	}
}
