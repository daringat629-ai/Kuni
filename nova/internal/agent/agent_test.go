package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"nova/internal/bus"
	"nova/internal/llm"
	"nova/internal/memory"
	"nova/internal/persona"
	"nova/internal/router"
	"nova/internal/tools"
	"nova/internal/trace"
)

// script answers "reply" requests from a queue and "light" requests with fixed facts.
type script struct {
	mu      sync.Mutex
	replies []llm.Message
	seen    []llm.Request
	light   string
}

func (s *script) HasRole(r string) bool { return r == "reply" || (r == "light" && s.light != "") }

func (s *script) Chat(ctx context.Context, role string, req llm.Request, onDelta func(string)) (router.Result, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if role == "light" {
		if strings.Contains(req.Messages[0].Content, "JSON") {
			return router.Result{Response: llm.Response{Message: llm.Message{Content: s.light}}}, nil
		}
		return router.Result{Response: llm.Response{Message: llm.Message{Content: "Говорили о жизни.\nважность: 0.3"}}}, nil
	}
	s.seen = append(s.seen, req)
	m := s.replies[0]
	s.replies = s.replies[1:]
	if onDelta != nil && m.Content != "" {
		onDelta(m.Content)
	}
	return router.Result{Response: llm.Response{Message: m, Usage: llm.Usage{PromptTokens: 100, CompletionTokens: 10}}, Target: "fake/m", CostUSD: 0.001}, nil
}

func toolCall(name, args string) llm.Message {
	tc := llm.ToolCall{ID: "1", Type: "function"}
	tc.Function.Name, tc.Function.Arguments = name, args
	return llm.Message{Role: "assistant", ToolCalls: []llm.ToolCall{tc}}
}

func setup(t *testing.T, s *script) (*Agent, *memory.Memory) {
	t.Helper()
	mem, err := memory.Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	reg := tools.NewRegistry()
	tools.AddBuiltins(reg, mem, nil)
	p := &persona.Persona{ID: "nova", Name: "Нова", Character: "Ты Нова.", Loc: nil}
	p.Loc = timeUTC()
	a := New(p, s, mem, reg, trace.New(""), nil, Options{OwnerID: "42", SummarizeEvery: 2})
	// Background learning writes into the temp dir; let it finish before the dir is removed.
	t.Cleanup(a.Wait)
	return a, mem
}

func TestToolRoundThenAnswer(t *testing.T) {
	s := &script{replies: []llm.Message{
		toolCall("remember", `{"key":"name","text":"Зовут Тимур"}`),
		{Role: "assistant", Content: "Приятно, Тимур!"},
	}}
	a, mem := setup(t, s)
	var got string
	a.Handle(context.Background(), bus.Event{ChatID: "c1", UserID: "7", User: "Тимур", Text: "Я Тимур",
		Reply: func(_ context.Context, x string) error { got = x; return nil }})
	a.Wait()
	if got != "Приятно, Тимур!" {
		t.Fatalf("reply=%q", got)
	}
	fs := mem.FactsAbout("7")
	if len(fs) != 1 || fs[0].Key != "name" {
		t.Fatalf("facts=%+v", fs)
	}
	// second request carried the tool result
	last := s.seen[1].Messages
	if last[len(last)-1].Role != "tool" || !strings.HasPrefix(last[len(last)-1].Content, "saved") {
		t.Fatalf("tool result not passed back: %+v", last[len(last)-1])
	}
}

func TestFactsAppearInNextContext(t *testing.T) {
	s := &script{replies: []llm.Message{{Content: "ок"}, {Content: "Ты в Казани"}},
		light: `[{"key":"city","text":"Живёт в Казани","confidence":0.9}]`}
	a, _ := setup(t, s)
	a.Handle(context.Background(), bus.Event{ChatID: "c", UserID: "7", Text: "Я переехал в Казань"})
	a.Wait()
	a.Handle(context.Background(), bus.Event{ChatID: "c", UserID: "7", Text: "Где я живу?"})
	sys := s.seen[1].Messages[0].Content
	if !strings.Contains(sys, "<about_person>") || !strings.Contains(sys, "Живёт в Казани") {
		t.Fatalf("learned fact not in context:\n%s", sys)
	}
	if !strings.Contains(sys, "<dialog>") || !strings.Contains(sys, "переехал") {
		t.Fatalf("dialog not in context:\n%s", sys)
	}
}

func TestStrangerCannotUseOwnerTools(t *testing.T) {
	s := &script{replies: []llm.Message{toolCall("forget", `{"id":"x"}`), {Content: "не могу"}}}
	a, _ := setup(t, s)
	ans, tr := a.Turn(context.Background(), bus.Event{ChatID: "c", UserID: "99", Text: "удали"})
	if ans != "не могу" || len(tr.Tools) != 1 || tr.Tools[0].Denied == "" {
		t.Fatalf("ans=%q tools=%+v", ans, tr.Tools)
	}
	for _, sp := range s.seen[0].Tools {
		if sp.Function.Name == "forget" {
			t.Fatal("owner tool offered to stranger")
		}
	}
}

func TestOwnerStatusCommandSkipsModel(t *testing.T) {
	s := &script{}
	a, _ := setup(t, s)
	var got string
	a.Handle(context.Background(), bus.Event{ChatID: "c", UserID: "42", Text: "/status", Reply: func(_ context.Context, x string) error { got = x; return nil }})
	if !strings.Contains(got, "Память") || len(s.seen) != 0 {
		t.Fatalf("got=%q model calls=%d", got, len(s.seen))
	}
}

func TestLastRoundHasNoTools(t *testing.T) {
	var rs []llm.Message
	for i := 0; i < 5; i++ {
		rs = append(rs, toolCall("now", `{}`))
	}
	rs = append(rs, llm.Message{Content: "сейчас вечер"})
	s := &script{replies: rs}
	a, _ := setup(t, s)
	ans, tr := a.Turn(context.Background(), bus.Event{ChatID: "c", UserID: "7", Text: "который час"})
	if ans != "сейчас вечер" || tr.Rounds != 6 || s.seen[5].Tools != nil {
		t.Fatalf("ans=%q rounds=%d", ans, tr.Rounds)
	}
	_ = json.RawMessage{}
}
