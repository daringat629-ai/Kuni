// Package trace records one line per turn: what the model saw, which model answered, how long it
// took and what it cost. This is what makes "better than before" measurable.
package trace

import (
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"time"

	"nova/internal/ctxb"
)

type ToolUse struct {
	Name   string `json:"name"`
	Denied string `json:"denied,omitempty"`
	Error  string `json:"error,omitempty"`
	Ms     int64  `json:"ms"`
}

type Turn struct {
	At          time.Time     `json:"at"`
	Persona     string        `json:"persona"`
	Channel     string        `json:"channel"`
	ChatID      string        `json:"chat_id"`
	Blocks      []ctxb.Placed `json:"blocks"`
	CtxTokens   int           `json:"ctx_tokens"`
	Rounds      int           `json:"rounds"`
	Targets     []string      `json:"targets"`
	Fallbacks   int           `json:"fallbacks"`
	TokensIn    int           `json:"tokens_in"`
	TokensOut   int           `json:"tokens_out"`
	Cached      int           `json:"cached"`
	CostUSD     float64       `json:"cost_usd"`
	FirstWordMs int64         `json:"first_word_ms,omitempty"`
	TotalMs     int64         `json:"total_ms"`
	Tools       []ToolUse     `json:"tools,omitempty"`
	Tainted     bool          `json:"tainted,omitempty"`
	Error       string        `json:"error,omitempty"`
}

type Writer struct {
	mu   sync.Mutex
	path string
	last []Turn
}

func New(dir string) *Writer { return &Writer{path: filepath.Join(dir, "trace.jsonl")} }

// Write appends a turn. Errors are ignored on purpose: tracing must never break a conversation.
func (w *Writer) Write(t Turn) {
	b, err := json.Marshal(t)
	if err != nil {
		return
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	w.last = append(w.last, t)
	if len(w.last) > 200 {
		w.last = w.last[len(w.last)-200:]
	}
	if w.path == "" {
		return
	}
	_ = os.MkdirAll(filepath.Dir(w.path), 0o700)
	f, err := os.OpenFile(w.path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
	if err != nil {
		return
	}
	defer f.Close()
	_, _ = f.Write(append(b, '\n'))
}

// Recent returns the last turns kept in memory.
func (w *Writer) Recent() []Turn {
	w.mu.Lock()
	defer w.mu.Unlock()
	return append([]Turn(nil), w.last...)
}
