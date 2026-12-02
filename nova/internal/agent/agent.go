// Package agent runs turns: an event comes in, the context is packed within budget, the model
// thinks and uses tools for a few rounds, the answer goes back, and memory learns from the talk.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"nova/internal/bus"
	"nova/internal/ctxb"
	"nova/internal/llm"
	"nova/internal/memory"
	"nova/internal/persona"
	"nova/internal/router"
	"nova/internal/tools"
	"nova/internal/trace"
)

// Model is what the agent needs from the router.
type Model interface {
	Chat(ctx context.Context, role string, req llm.Request, onDelta func(string)) (router.Result, error)
	HasRole(role string) bool
}

type Options struct {
	ContextTokens int
	ReplyTokens   int
	MaxRounds     int
	OwnerID       string
	// SummarizeEvery: after this many user messages in a chat, the talk is summarized into an episode.
	SummarizeEvery int
	// Parallel: how many chats are handled at once.
	Parallel int
}

type Agent struct {
	p     *persona.Persona
	model Model
	mem   *memory.Memory
	tools *tools.Registry
	tr    *trace.Writer
	log   *slog.Logger
	opt   Options
	now   func() time.Time

	locks  sync.Map // chatID -> *sync.Mutex
	mu     sync.Mutex
	counts map[string]int // user messages since last summary, per chat
	bg     sync.WaitGroup
	sem    chan struct{}
	Status func() string // extra lines for /status (router, memory), set by the app
}

func New(p *persona.Persona, model Model, mem *memory.Memory, reg *tools.Registry, tr *trace.Writer, log *slog.Logger, opt Options) *Agent {
	if log == nil {
		log = slog.Default()
	}
	if opt.ContextTokens <= 0 {
		opt.ContextTokens = 12000
	}
	if opt.ReplyTokens <= 0 {
		opt.ReplyTokens = 800
	}
	if opt.MaxRounds <= 0 {
		opt.MaxRounds = 6
	}
	if opt.SummarizeEvery <= 0 {
		opt.SummarizeEvery = 12
	}
	if opt.Parallel <= 0 {
		opt.Parallel = 4
	}
	return &Agent{p: p, model: model, mem: mem, tools: reg, tr: tr, log: log.With("persona", p.ID), opt: opt,
		now: time.Now, counts: map[string]int{}, sem: make(chan struct{}, opt.Parallel)}
}

// Run handles events until the channel closes or ctx ends, then waits for running turns.
func (a *Agent) Run(ctx context.Context, events <-chan bus.Event) {
	var wg sync.WaitGroup
	for {
		select {
		case <-ctx.Done():
			wg.Wait()
			a.bg.Wait()
			return
		case e, ok := <-events:
			if !ok {
				wg.Wait()
				a.bg.Wait()
				return
			}
			if e.Persona != "" && e.Persona != a.p.ID {
				continue
			}
			a.sem <- struct{}{}
			wg.Add(1)
			go func() {
				defer func() { <-a.sem; wg.Done() }()
				defer func() {
					if r := recover(); r != nil {
						a.log.Error("turn panicked", "chat", e.ChatID, "panic", r)
					}
				}()
				a.Handle(ctx, e)
			}()
		}
	}
}

func (a *Agent) chatLock(id string) *sync.Mutex {
	l, _ := a.locks.LoadOrStore(id, &sync.Mutex{})
	return l.(*sync.Mutex)
}

func (a *Agent) isOwner(e bus.Event) bool {
	return e.Channel == "console" || (a.opt.OwnerID != "" && e.UserID == a.opt.OwnerID)
}

// Handle runs one turn for e and sends the answer through e.Reply.
func (a *Agent) Handle(ctx context.Context, e bus.Event) {
	l := a.chatLock(e.ChatID)
	l.Lock()
	defer l.Unlock()

	if strings.HasPrefix(e.Text, "/") && a.isOwner(e) {
		if out, ok := a.command(e); ok {
			a.reply(ctx, e, out)
			return
		}
	}
	answer, t := a.Turn(ctx, e)
	if t.Error != "" && answer == "" {
		answer = "Не получилось ответить: модель сейчас недоступна. Попробую снова на следующем сообщении."
		if strings.Contains(t.Error, router.ErrBudget.Error()) {
			answer = "На сегодня бюджет на модель закончился."
		}
	}
	if answer != "" && (e.Delta == nil || t.FirstWordMs == 0) {
		a.reply(ctx, e, answer)
	}
}

func (a *Agent) reply(ctx context.Context, e bus.Event, text string) {
	if e.Reply == nil {
		return
	}
	if err := e.Reply(ctx, text); err != nil {
		a.log.Warn("reply failed", "chat", e.ChatID, "err", err)
	}
}

// Turn produces the answer to e without sending it. It records memory and the trace.
func (a *Agent) Turn(ctx context.Context, e bus.Event) (string, trace.Turn) {
	start := a.now()
	tr := trace.Turn{At: start, Persona: a.p.ID, Channel: e.Channel, ChatID: e.ChatID}
	defer func() {
		tr.TotalMs = a.now().Sub(start).Milliseconds()
		if a.tr != nil {
			a.tr.Write(tr)
		}
	}()

	history := a.mem.Dialog(e.ChatID)
	_ = a.mem.AddLine(e.ChatID, memory.Line{Role: "user", Name: e.User, Text: e.Text})

	built := ctxb.Build(a.blocks(ctx, e, history), a.opt.ContextTokens-a.opt.ReplyTokens)
	tr.Blocks, tr.CtxTokens = built.Blocks, built.Tokens

	owner := a.isOwner(e)
	msgs := []llm.Message{
		{Role: "system", Content: built.Text},
		{Role: "user", Content: userLine(e)},
	}
	specs := a.tools.Specs(owner)
	turn := &tools.Turn{}
	call := tools.Call{ChatID: e.ChatID, UserID: e.UserID, IsOwner: owner}

	var answer string
	streamed := false
	for round := 0; round < a.opt.MaxRounds; round++ {
		tr.Rounds = round + 1
		req := llm.Request{Messages: msgs, Tools: specs, MaxTokens: a.opt.ReplyTokens}
		if round == a.opt.MaxRounds-1 {
			req.Tools = nil // last round: must answer in words
		}
		var onDelta func(string)
		if e.Delta != nil {
			onDelta = func(s string) {
				if tr.FirstWordMs == 0 {
					tr.FirstWordMs = a.now().Sub(start).Milliseconds()
				}
				streamed = true
				e.Delta(s)
			}
		}
		res, err := a.model.Chat(ctx, "reply", req, onDelta)
		tr.Fallbacks += len(res.Attempts)
		if err != nil {
			tr.Error = err.Error()
			a.log.Error("turn failed", "chat", e.ChatID, "err", err)
			return "", tr
		}
		tr.Targets = append(tr.Targets, res.Target)
		tr.TokensIn += res.Usage.PromptTokens
		tr.TokensOut += res.Usage.CompletionTokens
		tr.Cached += res.Usage.CachedTokens
		tr.CostUSD += res.CostUSD
		m := res.Message
		if len(m.ToolCalls) == 0 {
			answer = strings.TrimSpace(m.Content)
			break
		}
		msgs = append(msgs, m)
		for _, tc := range m.ToolCalls {
			c := call
			c.Args = json.RawMessage(tc.Function.Arguments)
			if len(c.Args) == 0 {
				c.Args = json.RawMessage("{}")
			}
			t0 := a.now()
			out, err := a.tools.Invoke(ctx, turn, tc.Function.Name, c)
			use := trace.ToolUse{Name: tc.Function.Name, Ms: a.now().Sub(t0).Milliseconds()}
			if err != nil {
				if d := a.tools.Check(turn, tc.Function.Name, c); !d.Allow && out == "" {
					use.Denied = err.Error()
				} else {
					use.Error = err.Error()
				}
				out = "error: " + err.Error()
			}
			tr.Tools = append(tr.Tools, use)
			msgs = append(msgs, llm.Message{Role: "tool", ToolCallID: tc.ID, Content: out})
		}
	}
	tr.Tainted = turn.Tainted
	if streamed && e.Delta != nil {
		e.Delta("\n")
	}
	if answer != "" {
		_ = a.mem.AddLine(e.ChatID, memory.Line{Role: "assistant", Name: a.p.Name, Text: answer})
		a.afterTurn(e)
	}
	return answer, tr
}

func userLine(e bus.Event) string {
	if e.User == "" {
		return e.Text
	}
	return e.User + ": " + e.Text
}

// blocks lists everything the model could read, with priorities. ctxb decides what fits.
func (a *Agent) blocks(ctx context.Context, e bus.Event, history []memory.Line) []ctxb.Block {
	now := a.now().In(a.p.Loc)
	bs := []ctxb.Block{
		{Name: "character", Text: a.p.Character, Priority: 100, Stable: true},
		{Name: "rules", Text: a.p.Rules, Priority: 99, Stable: true},
		{Name: "now", Text: fmt.Sprintf("%s, %s. Канал: %s. Собеседник: %s (id %s)%s.",
			now.Format("Monday 2006-01-02 15:04"), a.p.Timezone, e.Channel, e.User, e.UserID, ownerNote(a.isOwner(e))), Priority: 95},
	}
	// facts about the person
	if fs := a.mem.FactsAbout(e.UserID); len(fs) > 0 {
		var sb strings.Builder
		for _, f := range fs {
			fmt.Fprintf(&sb, "- %s: %s\n", f.Key, f.Text)
		}
		bs = append(bs, ctxb.Block{Name: "about_person", Text: sb.String(), Priority: 85, Min: 120, Max: 1500})
	}
	// what the persona knows about herself
	if fs := a.mem.FactsAbout("self"); len(fs) > 0 {
		var sb strings.Builder
		for _, f := range fs {
			fmt.Fprintf(&sb, "- %s: %s\n", f.Key, f.Text)
		}
		bs = append(bs, ctxb.Block{Name: "about_self", Text: sb.String(), Priority: 50, Min: 80, Max: 600})
	}
	// recall by the current message plus the last lines
	q := e.Text
	if n := len(history); n > 0 {
		q = history[n-1].Text + " " + q
	}
	if hits := a.mem.Search(ctx, q, e.UserID, 6); len(hits) > 0 {
		var sb strings.Builder
		for _, h := range hits {
			if h.Fact != nil && h.Fact.Subject == e.UserID {
				continue // already in about_person
			}
			fmt.Fprintf(&sb, "- (%s, %s) %s\n", h.Kind, h.At.In(a.p.Loc).Format("2006-01-02"), h.Text)
		}
		bs = append(bs, ctxb.Block{Name: "memories", Text: sb.String(), Priority: 70, Min: 100, Max: 1200})
	}
	if len(history) > 0 {
		var sb strings.Builder
		for _, l := range history {
			who := l.Name
			if who == "" {
				who = l.Role
			}
			fmt.Fprintf(&sb, "[%s] %s: %s\n", l.At.In(a.p.Loc).Format("01-02 15:04"), who, oneLine(l.Text))
		}
		bs = append(bs, ctxb.Block{Name: "dialog", Text: sb.String(), Priority: 80, Min: 300, CutFromStart: true})
	}
	return bs
}

func ownerNote(owner bool) string {
	if owner {
		return ", это твой хозяин"
	}
	return ""
}

func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

// afterTurn learns in the background: facts from the last exchange, an episode every N messages.
func (a *Agent) afterTurn(e bus.Event) {
	if !a.model.HasRole("light") {
		return
	}
	a.mu.Lock()
	a.counts[e.ChatID]++
	summarize := a.counts[e.ChatID] >= a.opt.SummarizeEvery
	if summarize {
		a.counts[e.ChatID] = 0
	}
	a.mu.Unlock()
	a.bg.Add(1)
	go func() {
		defer a.bg.Done()
		ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
		defer cancel()
		if err := a.learnFacts(ctx, e); err != nil {
			a.log.Debug("learn facts", "err", err)
		}
		if summarize {
			if err := a.summarize(ctx, e); err != nil {
				a.log.Debug("summarize", "err", err)
			}
		}
	}()
}

const factPrompt = `Из последнего обмена репликами выпиши НОВЫЕ долговременные факты о собеседнике (имя, город, работа, близкие, вкусы, планы, важные события). Не выписывай то, что уже есть в списке известного, и мимолётное (настроение на минуту, погоду).
Ответ строго JSON-массив: [{"key":"короткая_тема","text":"факт одной фразой","confidence":0.0-1.0}]. Нет фактов — [].`

func (a *Agent) learnFacts(ctx context.Context, e bus.Event) error {
	d := a.mem.Dialog(e.ChatID)
	if len(d) > 4 {
		d = d[len(d)-4:]
	}
	var sb strings.Builder
	sb.WriteString("Известно:\n")
	for _, f := range a.mem.FactsAbout(e.UserID) {
		fmt.Fprintf(&sb, "- %s: %s\n", f.Key, f.Text)
	}
	sb.WriteString("\nОбмен:\n")
	for _, l := range d {
		fmt.Fprintf(&sb, "%s: %s\n", l.Role, oneLine(l.Text))
	}
	res, err := a.model.Chat(ctx, "light", llm.Request{MaxTokens: 400, Messages: []llm.Message{
		{Role: "system", Content: factPrompt}, {Role: "user", Content: sb.String()}}}, nil)
	if err != nil {
		return err
	}
	var facts []struct {
		Key        string  `json:"key"`
		Text       string  `json:"text"`
		Confidence float64 `json:"confidence"`
	}
	if err := json.Unmarshal([]byte(jsonPart(res.Message.Content, '[', ']')), &facts); err != nil {
		return fmt.Errorf("facts json: %w", err)
	}
	for _, f := range facts {
		if f.Key == "" || f.Text == "" || f.Confidence < 0.5 {
			continue
		}
		if _, err := a.mem.Remember(ctx, memory.Fact{Subject: e.UserID, Key: f.Key, Text: f.Text, Confidence: f.Confidence,
			Source: "learned:" + e.ChatID + " " + a.now().Format("2006-01-02")}); err != nil {
			return err
		}
	}
	return nil
}

const episodePrompt = `Сожми разговор в 2–4 предложения от третьего лица: о чём говорили, что решили, что важно помнить. В конце отдельной строкой "важность: X" где X от 0 до 1.`

func (a *Agent) summarize(ctx context.Context, e bus.Event) error {
	d := a.mem.Dialog(e.ChatID)
	if len(d) > a.opt.SummarizeEvery*2 {
		d = d[len(d)-a.opt.SummarizeEvery*2:]
	}
	if len(d) == 0 {
		return errors.New("empty dialog")
	}
	var sb strings.Builder
	for _, l := range d {
		fmt.Fprintf(&sb, "%s: %s\n", l.Name+"("+l.Role+")", oneLine(l.Text))
	}
	res, err := a.model.Chat(ctx, "light", llm.Request{MaxTokens: 300, Messages: []llm.Message{
		{Role: "system", Content: episodePrompt}, {Role: "user", Content: sb.String()}}}, nil)
	if err != nil {
		return err
	}
	text, imp := splitImportance(res.Message.Content)
	return a.mem.AddEpisode(ctx, memory.Episode{ChatID: e.ChatID, People: []string{e.UserID}, Text: text, Importance: imp})
}

func splitImportance(s string) (string, float64) {
	imp := 0.5
	lines := strings.Split(strings.TrimSpace(s), "\n")
	if n := len(lines); n > 1 {
		last := strings.ToLower(strings.TrimSpace(lines[n-1]))
		if strings.HasPrefix(last, "важность:") {
			var v float64
			if _, err := fmt.Sscanf(strings.TrimSpace(strings.TrimPrefix(last, "важность:")), "%g", &v); err == nil && v >= 0 && v <= 1 {
				imp = v
			}
			lines = lines[:n-1]
		}
	}
	return strings.TrimSpace(strings.Join(lines, "\n")), imp
}

func jsonPart(s string, open, close byte) string {
	i := strings.IndexByte(s, open)
	j := strings.LastIndexByte(s, close)
	if i < 0 || j < i {
		return string([]byte{open, close})
	}
	return s[i : j+1]
}

// command handles owner commands without the model.
func (a *Agent) command(e bus.Event) (string, bool) {
	switch strings.Fields(e.Text)[0] {
	case "/status":
		f, ep, chats := a.mem.Stats()
		out := fmt.Sprintf("%s работает. Память: фактов %d, эпизодов %d, чатов %d.", a.p.Name, f, ep, chats)
		if a.Status != nil {
			out += "\n" + a.Status()
		}
		return out, true
	case "/facts":
		var sb strings.Builder
		for _, fa := range a.mem.FactsAbout(e.UserID) {
			fmt.Fprintf(&sb, "%s  %s: %s (%.1f)\n", fa.ID, fa.Key, fa.Text, fa.Confidence)
		}
		if sb.Len() == 0 {
			return "Фактов о тебе пока нет.", true
		}
		return sb.String(), true
	case "/trace":
		if a.tr == nil {
			return "трасса выключена", true
		}
		r := a.tr.Recent()
		if len(r) == 0 {
			return "ходов ещё не было", true
		}
		t := r[len(r)-1]
		b, _ := json.MarshalIndent(t, "", "  ")
		return string(b), true
	}
	return "", false
}

// Wait blocks until background learning finishes (tests, shutdown).
func (a *Agent) Wait() { a.bg.Wait() }
