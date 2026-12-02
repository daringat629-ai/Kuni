// Package memory keeps three layers:
//
//   - dialog: the last messages of each chat (working memory);
//   - episodes: short summaries of finished conversations (what happened, when, with whom);
//   - facts: structured knowledge about people and the world — subject, key, text, confidence and
//     source. A new fact with the same subject and key replaces the old one (the old one stays in
//     history), so contradictions do not pile up.
//
// Search is hybrid: BM25 over words plus cosine over embeddings when an embedder is available,
// then boosted by recency and importance. Without embeddings it still works on words alone.
package memory

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"math"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
	"unicode"

	"nova/internal/store"
)

// Embedder turns texts into vectors. The router implements it.
type Embedder interface {
	Embed(ctx context.Context, inputs []string) ([][]float64, error)
}

type Fact struct {
	ID         string    `json:"id"`
	Subject    string    `json:"subject"` // user id, "self" (the persona) or "world"
	Key        string    `json:"key"`     // short topic: "city", "job", "likes.music"
	Text       string    `json:"text"`
	Confidence float64   `json:"confidence"`
	Source     string    `json:"source"` // where it came from: "chat:123 2026-12-02", "owner", "tool:fetch_url"
	Created    time.Time `json:"created"`
	Updated    time.Time `json:"updated"`
	Vec        []float64 `json:"vec,omitempty"`
	History    []string  `json:"history,omitempty"` // older texts this fact replaced
}

type Episode struct {
	ID         string    `json:"id"`
	ChatID     string    `json:"chat_id"`
	People     []string  `json:"people,omitempty"`
	Text       string    `json:"text"`
	Importance float64   `json:"importance"` // 0..1
	At         time.Time `json:"at"`
	Vec        []float64 `json:"vec,omitempty"`
}

type Line struct {
	Role string    `json:"role"` // "user" | "assistant"
	Name string    `json:"name,omitempty"`
	Text string    `json:"text"`
	At   time.Time `json:"at"`
}

type data struct {
	Facts    []*Fact           `json:"facts"`
	Episodes []*Episode        `json:"episodes"`
	Dialogs  map[string][]Line `json:"dialogs"`
}

type Memory struct {
	mu      sync.Mutex
	path    string
	d       data
	emb     Embedder
	now     func() time.Time
	dialogN int
}

// Open loads dir/memory.json (or starts empty).
func Open(dir string, emb Embedder) (*Memory, error) {
	m := &Memory{path: filepath.Join(dir, "memory.json"), emb: emb, now: time.Now, dialogN: 60}
	if err := store.LoadJSON(m.path, &m.d); err != nil {
		return nil, err
	}
	if m.d.Dialogs == nil {
		m.d.Dialogs = map[string][]Line{}
	}
	return m, nil
}

// SetClock replaces time.Now (tests).
func (m *Memory) SetClock(f func() time.Time) { m.now = f }

func (m *Memory) saveLocked() error { return store.SaveJSON(m.path, m.d) }

func newID() string {
	b := make([]byte, 6)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

func (m *Memory) embed(ctx context.Context, text string) []float64 {
	if m.emb == nil {
		return nil
	}
	v, err := m.emb.Embed(ctx, []string{text})
	if err != nil || len(v) == 0 {
		return nil
	}
	return v[0]
}

// --- dialog (working memory) ---

// AddLine appends a line to a chat's dialog, keeping the last dialogN lines.
func (m *Memory) AddLine(chatID string, l Line) error {
	if l.At.IsZero() {
		l.At = m.now()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	d := append(m.d.Dialogs[chatID], l)
	if len(d) > m.dialogN {
		d = d[len(d)-m.dialogN:]
	}
	m.d.Dialogs[chatID] = d
	return m.saveLocked()
}

// Dialog returns a copy of a chat's recent lines.
func (m *Memory) Dialog(chatID string) []Line {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Line(nil), m.d.Dialogs[chatID]...)
}

// --- facts ---

// Remember stores a fact. Same subject+key replaces the text (keeping the old one in History).
func (m *Memory) Remember(ctx context.Context, f Fact) (*Fact, error) {
	f.Subject = strings.TrimSpace(f.Subject)
	f.Key = normKey(f.Key)
	f.Text = strings.TrimSpace(f.Text)
	if f.Subject == "" {
		f.Subject = "world"
	}
	if f.Confidence <= 0 || f.Confidence > 1 {
		f.Confidence = 0.7
	}
	vec := m.embed(ctx, f.Subject+" "+f.Key+": "+f.Text)
	now := m.now()
	m.mu.Lock()
	defer m.mu.Unlock()
	if f.Key != "" {
		for _, old := range m.d.Facts {
			if old.Subject == f.Subject && old.Key == f.Key {
				if old.Text != f.Text {
					old.History = append(old.History, old.Text)
					if len(old.History) > 5 {
						old.History = old.History[len(old.History)-5:]
					}
				}
				old.Text, old.Confidence, old.Source, old.Updated = f.Text, f.Confidence, f.Source, now
				if vec != nil {
					old.Vec = vec
				}
				return old, m.saveLocked()
			}
		}
	}
	f.ID, f.Created, f.Updated, f.Vec = newID(), now, now, vec
	nf := f
	m.d.Facts = append(m.d.Facts, &nf)
	return &nf, m.saveLocked()
}

// Forget removes a fact by id.
func (m *Memory) Forget(id string) bool {
	m.mu.Lock()
	defer m.mu.Unlock()
	for i, f := range m.d.Facts {
		if f.ID == id {
			m.d.Facts = append(m.d.Facts[:i], m.d.Facts[i+1:]...)
			_ = m.saveLocked()
			return true
		}
	}
	return false
}

// FactsAbout returns every fact about a subject, newest first.
func (m *Memory) FactsAbout(subject string) []Fact {
	m.mu.Lock()
	defer m.mu.Unlock()
	var out []Fact
	for _, f := range m.d.Facts {
		if f.Subject == subject {
			c := *f
			c.Vec = nil
			out = append(out, c)
		}
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Updated.After(out[j].Updated) })
	return out
}

// --- episodes ---

// AddEpisode stores a summary of a finished conversation.
func (m *Memory) AddEpisode(ctx context.Context, e Episode) error {
	if strings.TrimSpace(e.Text) == "" {
		return nil
	}
	if e.At.IsZero() {
		e.At = m.now()
	}
	e.ID = newID()
	e.Vec = m.embed(ctx, e.Text)
	m.mu.Lock()
	defer m.mu.Unlock()
	m.d.Episodes = append(m.d.Episodes, &e)
	return m.saveLocked()
}

// --- search ---

// Hit is one search result.
type Hit struct {
	Kind  string // "fact" | "episode"
	Text  string
	Score float64
	At    time.Time
	Fact  *Fact
}

type doc struct {
	kind  string
	text  string
	vec   []float64
	at    time.Time
	imp   float64
	fact  *Fact
	terms []string
}

// Search finds the n most relevant facts and episodes for query. subject, if set, boosts facts
// about that person.
func (m *Memory) Search(ctx context.Context, query string, subject string, n int) []Hit {
	qv := m.embed(ctx, query)
	qt := Terms(query)
	m.mu.Lock()
	docs := make([]doc, 0, len(m.d.Facts)+len(m.d.Episodes))
	for _, f := range m.d.Facts {
		t := f.Subject + " " + f.Key + ": " + f.Text
		docs = append(docs, doc{kind: "fact", text: f.Text, vec: f.Vec, at: f.Updated, imp: f.Confidence, fact: f, terms: Terms(f.Key + " " + f.Text)})
		_ = t
	}
	for _, e := range m.d.Episodes {
		docs = append(docs, doc{kind: "episode", text: e.Text, vec: e.Vec, at: e.At, imp: e.Importance, terms: Terms(e.Text)})
	}
	now := m.now()
	m.mu.Unlock()
	if len(docs) == 0 {
		return nil
	}
	bm := bm25(qt, docs)
	maxBM := 0.0
	for _, s := range bm {
		maxBM = math.Max(maxBM, s)
	}
	hits := make([]Hit, 0, len(docs))
	for i, d := range docs {
		lex := 0.0
		if maxBM > 0 {
			lex = bm[i] / maxBM
		}
		sem := 0.0
		hasSem := qv != nil && d.vec != nil
		if hasSem {
			sem = math.Max(0, cosine(qv, d.vec))
		}
		var score float64
		if hasSem {
			score = 0.45*lex + 0.55*sem
		} else {
			score = lex
		}
		if score < 0.05 && !(d.kind == "fact" && subject != "" && d.fact.Subject == subject) {
			continue
		}
		age := now.Sub(d.at).Hours() / 24
		score *= 1 + 0.25*math.Exp(-age/30) + 0.2*d.imp // fresh and important first
		if d.kind == "fact" && subject != "" && d.fact.Subject == subject {
			score += 0.3
		}
		h := Hit{Kind: d.kind, Text: d.text, Score: score, At: d.at}
		if d.fact != nil {
			c := *d.fact
			c.Vec = nil
			h.Fact = &c
		}
		hits = append(hits, h)
	}
	sort.SliceStable(hits, func(i, j int) bool { return hits[i].Score > hits[j].Score })
	if len(hits) > n {
		hits = hits[:n]
	}
	return hits
}

func bm25(q []string, docs []doc) []float64 {
	const k1, b = 1.4, 0.75
	N := float64(len(docs))
	df := map[string]int{}
	total := 0
	for _, d := range docs {
		total += len(d.terms)
		seen := map[string]bool{}
		for _, t := range d.terms {
			if !seen[t] {
				df[t]++
				seen[t] = true
			}
		}
	}
	avg := float64(total) / N
	if avg == 0 {
		avg = 1
	}
	out := make([]float64, len(docs))
	for i, d := range docs {
		tf := map[string]int{}
		for _, t := range d.terms {
			tf[t]++
		}
		dl := float64(len(d.terms))
		for _, t := range q {
			f := float64(tf[t])
			if f == 0 {
				continue
			}
			idf := math.Log(1 + (N-float64(df[t])+0.5)/(float64(df[t])+0.5))
			out[i] += idf * f * (k1 + 1) / (f + k1*(1-b+b*dl/avg))
		}
	}
	return out
}

func cosine(a, b []float64) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		dot += a[i] * b[i]
		na += a[i] * a[i]
		nb += b[i] * b[i]
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / math.Sqrt(na*nb)
}

var stop = map[string]bool{
	"и": true, "в": true, "на": true, "не": true, "что": true, "я": true, "ты": true, "он": true, "она": true,
	"это": true, "с": true, "а": true, "как": true, "по": true, "но": true, "то": true, "у": true, "к": true,
	"the": true, "a": true, "an": true, "is": true, "to": true, "of": true, "and": true, "in": true, "it": true,
}

// Terms splits text into lowercase word stems. Words are cut to 5 letters: a crude stemmer that
// makes "Москва", "Москве", "Москву" one term without a dictionary.
func Terms(s string) []string {
	var out []string
	for _, w := range strings.FieldsFunc(strings.ToLower(s), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }) {
		if stop[w] || len([]rune(w)) < 2 {
			continue
		}
		r := []rune(w)
		if len(r) > 5 {
			r = r[:5]
		}
		out = append(out, string(r))
	}
	return out
}

func normKey(k string) string {
	k = strings.ToLower(strings.TrimSpace(k))
	return strings.Join(strings.Fields(k), "_")
}

// Stats counts what is stored.
func (m *Memory) Stats() (facts, episodes, chats int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.d.Facts), len(m.d.Episodes), len(m.d.Dialogs)
}
