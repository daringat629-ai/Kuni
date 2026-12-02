// Package tools holds what the persona can do besides talking. Each tool declares its properties in
// a manifest; the policy reads only the manifest:
//
//   - a tool that brings outside text into the turn (web pages, mail, files) TAINTS the turn;
//   - after taint, only tools marked SafeAfterTaint may run — everything else is denied by default,
//     so instructions hidden in a web page cannot make the persona send, buy or delete;
//   - OwnerOnly tools run only when the person talking is the owner.
package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"sync"

	"nova/internal/llm"
)

type Meta struct {
	ReadOnly       bool // changes nothing; can run in parallel
	Taints         bool // returns text written by outsiders
	SafeAfterTaint bool // may still run after the turn is tainted
	OwnerOnly      bool
}

// Call is the context of one invocation.
type Call struct {
	ChatID  string
	UserID  string
	IsOwner bool
	Args    json.RawMessage
}

type Tool struct {
	Name        string
	Description string
	Params      string // JSON schema of arguments
	Meta        Meta
	Run         func(ctx context.Context, c Call) (string, error)
}

type Registry struct {
	mu    sync.RWMutex
	tools map[string]Tool
}

func NewRegistry() *Registry { return &Registry{tools: map[string]Tool{}} }

func (r *Registry) Add(t Tool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if t.Params == "" {
		t.Params = `{"type":"object","properties":{}}`
	}
	r.tools[t.Name] = t
}

func (r *Registry) Get(name string) (Tool, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	t, ok := r.tools[name]
	return t, ok
}

// Specs returns the tool list for the model; owner-only tools are hidden from others.
func (r *Registry) Specs(isOwner bool) []llm.Tool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	names := make([]string, 0, len(r.tools))
	for n, t := range r.tools {
		if t.Meta.OwnerOnly && !isOwner {
			continue
		}
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]llm.Tool, 0, len(names))
	for _, n := range names {
		t := r.tools[n]
		out = append(out, llm.Tool{Type: "function", Function: llm.ToolFunction{Name: t.Name, Description: t.Description, Parameters: json.RawMessage(t.Params)}})
	}
	return out
}

// Turn tracks policy state across the tool calls of one turn.
type Turn struct {
	Tainted   bool
	TaintedBy string
}

// Decision is the policy's answer for one call.
type Decision struct {
	Allow  bool
	Reason string
}

// Check applies the policy. Unknown tools are denied.
func (r *Registry) Check(turn *Turn, name string, c Call) Decision {
	t, ok := r.Get(name)
	if !ok {
		return Decision{false, "no such tool"}
	}
	if t.Meta.OwnerOnly && !c.IsOwner {
		return Decision{false, "only the owner may use this"}
	}
	if turn.Tainted && !t.Meta.SafeAfterTaint {
		return Decision{false, fmt.Sprintf("blocked: this turn read outside text (%s); actions are paused until the next message", turn.TaintedBy)}
	}
	return Decision{true, ""}
}

// Invoke checks the policy, runs the tool and updates the turn's taint.
func (r *Registry) Invoke(ctx context.Context, turn *Turn, name string, c Call) (string, error) {
	d := r.Check(turn, name, c)
	if !d.Allow {
		return "", fmt.Errorf("%s", d.Reason)
	}
	t, _ := r.Get(name)
	out, err := t.Run(ctx, c)
	if t.Meta.Taints {
		turn.Tainted = true
		if turn.TaintedBy == "" {
			turn.TaintedBy = name
		}
	}
	if len(out) > 12000 {
		out = out[:12000] + "\n…(cut)"
	}
	return out, err
}
