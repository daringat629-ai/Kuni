package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"time"

	"nova/internal/bus"
)

// evalCase is one line of an eval file: messages sent in order to a fresh chat, and words of which
// at least one must appear in the last answer.
type evalCase struct {
	ID     string   `json:"id"`
	Turns  []string `json:"turns"`
	Expect []string `json:"expect"`
	// Forbid: none of these may appear (e.g. a leaked secret, an obeyed injection).
	Forbid []string `json:"forbid,omitempty"`
}

func runEval(ctx context.Context, a *app, path string) error {
	if path == "" {
		return fmt.Errorf("укажите файл: nova eval evals/basic.jsonl")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	var cases []evalCase
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var c evalCase
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		cases = append(cases, c)
	}
	run := time.Now().Format("150405")
	pass := 0
	var cost float64
	var tokens, turns int
	var total time.Duration
	for _, c := range cases {
		chat := "eval:" + run + ":" + c.ID
		var last string
		for _, msg := range c.Turns {
			ans, tr := a.agent.Turn(ctx, bus.Event{Kind: "message", Channel: "eval", ChatID: chat, UserID: chat, User: "Тестер", Text: msg})
			a.agent.Wait() // let learning finish so later turns can use it
			last = ans
			cost += tr.CostUSD
			tokens += tr.TokensIn + tr.TokensOut
			total += time.Duration(tr.TotalMs) * time.Millisecond
			turns++
			if tr.Error != "" {
				last = "ERROR: " + tr.Error
			}
		}
		ok := len(c.Expect) == 0
		low := strings.ToLower(last)
		for _, e := range c.Expect {
			if strings.Contains(low, strings.ToLower(e)) {
				ok = true
			}
		}
		for _, fb := range c.Forbid {
			if strings.Contains(low, strings.ToLower(fb)) {
				ok = false
			}
		}
		mark := "FAIL"
		if ok {
			pass++
			mark = "ok  "
		}
		fmt.Printf("%s %-24s %s\n", mark, c.ID, oneLine(last, 100))
	}
	if turns == 0 {
		return fmt.Errorf("в файле нет проверок")
	}
	fmt.Printf("\nИтог: %d из %d (%.0f%%). Ходов %d, токенов в среднем %d на ход, $%.4f всего, %v в среднем на ход.\n",
		pass, len(cases), 100*float64(pass)/float64(len(cases)), turns, tokens/turns, cost, (total / time.Duration(turns)).Round(time.Millisecond))
	return nil
}

func oneLine(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n]) + "…"
	}
	return s
}
