// Package ctxb builds what the model reads, inside a token budget.
//
// Every piece of context is a Block with a priority, a minimum and a maximum size. The builder
// first gives every block its minimum in priority order, then shares what is left by priority.
// A block that does not fit even at its minimum is dropped and reported, never silently cut in
// the middle of a sentence. Stable blocks go first so the provider's prompt cache can reuse them.
package ctxb

import (
	"sort"
	"strings"
	"unicode/utf8"
)

// Block is one piece of the system context.
type Block struct {
	Name     string
	Text     string
	Priority int  // higher = kept first
	Min      int  // tokens the block needs to be useful; 0 = whole block or nothing
	Max      int  // tokens the block may take at most; 0 = no cap
	Stable   bool // rarely changes (persona, rules): placed first for prompt caching
	// CutFromStart keeps the END of the text when the block is shortened (history: newest matters).
	CutFromStart bool
}

// Tokens estimates tokens without a tokenizer: ~4 bytes per token for Latin, ~2.2 characters for
// Cyrillic and other scripts. It errs on the high side so the budget is never exceeded in practice.
func Tokens(s string) int {
	if s == "" {
		return 0
	}
	ascii, other := 0, 0
	for _, r := range s {
		if r < 128 {
			ascii++
		} else {
			other++
		}
	}
	return ascii/4 + (other*10)/22 + 1
}

// Placed is how one block ended up.
type Placed struct {
	Name    string
	Tokens  int
	Cut     bool
	Dropped bool
}

// Result is the assembled context and a report of what happened to each block.
type Result struct {
	Text   string
	Tokens int
	Blocks []Placed
}

// Build packs blocks into budget tokens.
func Build(blocks []Block, budget int) Result {
	type item struct {
		Block
		need  int // full size
		alloc int
		order int
	}
	items := make([]*item, 0, len(blocks))
	for i, b := range blocks {
		if strings.TrimSpace(b.Text) == "" {
			continue
		}
		need := Tokens(b.Text) + 4 // tag overhead
		if b.Max > 0 && need > b.Max {
			need = b.Max
		}
		items = append(items, &item{Block: b, need: need, order: i})
	}
	byPrio := make([]*item, len(items))
	copy(byPrio, items)
	sort.SliceStable(byPrio, func(i, j int) bool { return byPrio[i].Priority > byPrio[j].Priority })

	left := budget
	// Pass 1: minimums (or the whole block when Min is 0) by priority.
	for _, it := range byPrio {
		want := it.Min
		if want <= 0 || want > it.need {
			want = it.need
		}
		if want <= left {
			it.alloc = want
			left -= want
		}
	}
	// Pass 2: grow placed blocks toward their full size by priority.
	for _, it := range byPrio {
		if it.alloc == 0 || left == 0 {
			continue
		}
		more := min(it.need-it.alloc, left)
		it.alloc += more
		left -= more
	}

	// Output order: stable blocks first (cache-friendly), then the rest, each in given order.
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].Stable != items[j].Stable {
			return items[i].Stable
		}
		return items[i].order < items[j].order
	})
	var sb strings.Builder
	res := Result{}
	for _, it := range items {
		p := Placed{Name: it.Name}
		if it.alloc == 0 {
			p.Dropped = true
			res.Blocks = append(res.Blocks, p)
			continue
		}
		text := it.Text
		if Tokens(text)+4 > it.alloc {
			text = fit(text, it.alloc-4, it.CutFromStart)
			p.Cut = true
		}
		p.Tokens = Tokens(text) + 4
		res.Tokens += p.Tokens
		sb.WriteString("<" + it.Name + ">\n" + strings.TrimSpace(text) + "\n</" + it.Name + ">\n\n")
		res.Blocks = append(res.Blocks, p)
	}
	res.Text = strings.TrimSpace(sb.String())
	return res
}

// fit shortens text to about tokens, cutting at a line or sentence boundary.
func fit(text string, tokens int, fromStart bool) string {
	if tokens <= 0 {
		return ""
	}
	lines := strings.Split(text, "\n")
	var keep []string
	used := 0
	if fromStart {
		for i := len(lines) - 1; i >= 0; i-- {
			t := Tokens(lines[i]) + 1
			if used+t > tokens {
				break
			}
			used += t
			keep = append([]string{lines[i]}, keep...)
		}
		if len(keep) < len(lines) {
			keep = append([]string{"…"}, keep...)
		}
		return strings.Join(keep, "\n")
	}
	for _, l := range lines {
		t := Tokens(l) + 1
		if used+t > tokens {
			// try to keep part of a long line, up to a sentence end
			if used == 0 {
				return cutRunes(l, tokens) + "…"
			}
			break
		}
		used += t
		keep = append(keep, l)
	}
	if len(keep) < len(lines) {
		keep = append(keep, "…")
	}
	return strings.Join(keep, "\n")
}

func cutRunes(s string, tokens int) string {
	// at most ~2 runes per token keeps us under budget for any script
	n := tokens * 2
	if utf8.RuneCountInString(s) <= n {
		return s
	}
	r := []rune(s)[:n]
	out := string(r)
	if i := strings.LastIndexAny(out, ".!?"); i > len(out)/2 {
		out = out[:i+1]
	}
	return out
}
