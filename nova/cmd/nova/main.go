// nova — ИИ-ядро нового поколения.
//
//	nova chat     разговор в консоли (ответ печатается по мере написания)
//	nova run      Telegram-бот (TELEGRAM_BOT_TOKEN, NOVA_OWNER_ID)
//	nova doctor   проверка конфига и связи с моделями
//	nova eval F   прогон набора проверочных диалогов из файла F (JSONL)
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"nova/internal/agent"
	"nova/internal/bus"
	"nova/internal/config"
	"nova/internal/llm"
	"nova/internal/memory"
	"nova/internal/persona"
	"nova/internal/router"
	"nova/internal/telegram"
	"nova/internal/tools"
	"nova/internal/trace"
)

type app struct {
	cfg   config.Config
	log   *slog.Logger
	r     *router.Router
	agent *agent.Agent
	p     *persona.Persona
}

func build(cfgPath string) (*app, error) {
	cfg, err := config.Load(cfgPath)
	if err != nil {
		return nil, err
	}
	var lvl slog.Level
	_ = lvl.UnmarshalText([]byte(cfg.LogLevel))
	log := slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: lvl}))

	backends := map[string]router.Backend{}
	for _, p := range cfg.Providers {
		backends[p.Name] = llm.New(p.BaseURL, p.APIKey, time.Duration(p.TimeoutSecs)*time.Second)
	}
	r, err := router.New(cfg, backends, log)
	if err != nil {
		return nil, err
	}
	p, err := persona.Load(cfg.Persona)
	if err != nil {
		return nil, fmt.Errorf("persona %s: %w", cfg.Persona, err)
	}
	dir := filepath.Join(cfg.DataDir, p.ID)
	var emb memory.Embedder
	if r.HasRole("embed") {
		emb = r
	}
	mem, err := memory.Open(dir, emb)
	if err != nil {
		return nil, err
	}
	reg := tools.NewRegistry()
	tools.AddBuiltins(reg, mem, p.Loc)
	a := agent.New(p, r, mem, reg, trace.New(dir), log, agent.Options{
		ContextTokens: cfg.ContextTokens, ReplyTokens: cfg.ReplyTokens, MaxRounds: cfg.MaxRounds, OwnerID: cfg.Telegram.OwnerID,
	})
	a.Status = func() string { return routerStatus(r) }
	return &app{cfg: cfg, log: log, r: r, agent: a, p: p}, nil
}

func routerStatus(r *router.Router) string {
	s := r.Stats()
	var sb strings.Builder
	fmt.Fprintf(&sb, "Сегодня потрачено $%.4f из $%.2f; токенов вход %d (из кэша %d), выход %d.\n", s.SpentUSD, s.BudgetUSD, s.TokensIn, s.CachedTokens, s.TokensOut)
	for _, t := range s.Targets {
		state := "ок"
		if t.Down {
			state = "отключена на время"
		}
		fmt.Fprintf(&sb, "  %-6s %-40s %s, успехов %d, сбоев %d, ср. %v\n", t.Role, t.Target, state, t.OK, t.Failed, t.AvgLatency.Round(time.Millisecond))
	}
	return strings.TrimRight(sb.String(), "\n")
}

func main() {
	cfgPath := flag.String("config", "nova.json", "config file")
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: nova [-config nova.json] chat|run|doctor|eval FILE")
	}
	flag.Parse()
	cmd := flag.Arg(0)
	if cmd == "" {
		cmd = "chat"
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	a, err := build(*cfgPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, "nova:", err)
		os.Exit(1)
	}
	switch cmd {
	case "chat":
		err = chat(ctx, a)
	case "run":
		err = run(ctx, a)
	case "doctor":
		err = doctor(ctx, a)
	case "eval":
		err = runEval(ctx, a, flag.Arg(1))
	default:
		flag.Usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "nova:", err)
		os.Exit(1)
	}
}

func chat(ctx context.Context, a *app) error {
	fmt.Printf("%s на связи. /status, /facts, /trace; Ctrl+D — выход.\n", a.p.Name)
	in := bufio.NewScanner(os.Stdin)
	user := os.Getenv("USER")
	if user == "" {
		user = "owner"
	}
	for {
		fmt.Print("> ")
		if !in.Scan() {
			fmt.Println()
			a.agent.Wait()
			return nil
		}
		text := strings.TrimSpace(in.Text())
		if text == "" {
			continue
		}
		e := bus.Event{Kind: "message", Channel: "console", ChatID: "console", UserID: "owner", User: user, Text: text,
			Reply: func(ctx context.Context, s string) error { fmt.Println(s); return nil }}
		if !strings.HasPrefix(text, "/") {
			fmt.Print(a.p.Name + ": ")
			e.Delta = func(s string) { fmt.Print(s) }
			e.Reply = func(ctx context.Context, s string) error { fmt.Println(s); return nil }
		}
		a.agent.Handle(ctx, e)
		if ctx.Err() != nil {
			return nil
		}
	}
}

func run(ctx context.Context, a *app) error {
	if a.cfg.Telegram.Token == "" {
		return fmt.Errorf("нужен TELEGRAM_BOT_TOKEN")
	}
	if a.cfg.Telegram.OwnerID == "" && len(a.cfg.Telegram.Allow) == 0 {
		return fmt.Errorf("нужен NOVA_OWNER_ID (ваш id в Telegram), чтобы бот не отвечал всем подряд")
	}
	b := bus.New()
	events := b.Subscribe(256)
	bot := telegram.New(a.cfg.Telegram.Token, a.cfg.Telegram.OwnerID, a.cfg.Telegram.Allow, "", a.log)
	done := make(chan struct{})
	go func() { a.agent.Run(ctx, events); close(done) }()
	err := bot.Run(ctx, b)
	<-ctx.Done()
	<-done
	return err
}

func doctor(ctx context.Context, a *app) error {
	fmt.Printf("Персонаж: %s (%s), часовой пояс %s\n", a.p.Name, a.p.Dir, a.p.Timezone)
	fmt.Printf("Бюджет контекста %d токенов, ответ до %d, раундов до %d, дневной бюджет $%.2f\n",
		a.cfg.ContextTokens, a.cfg.ReplyTokens, a.cfg.MaxRounds, a.cfg.DailyBudgetUSD)
	for _, p := range a.cfg.Providers {
		key := "нет ключа"
		if p.APIKey != "" {
			key = "ключ задан"
		}
		fmt.Printf("Провайдер %s: %s, %s\n", p.Name, p.BaseURL, key)
	}
	ctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	res, err := a.r.Chat(ctx, "reply", llm.Request{MaxTokens: 5, Messages: []llm.Message{{Role: "user", Content: "Ответь одним словом: ок"}}}, nil)
	if err != nil {
		fmt.Println("Модель для ответов: НЕ отвечает:", err)
	} else {
		fmt.Printf("Модель для ответов: %s отвечает за %v\n", res.Target, res.Latency.Round(time.Millisecond))
	}
	if a.r.HasRole("embed") {
		if _, err := a.r.Embed(ctx, []string{"проверка"}); err != nil {
			fmt.Println("Эмбеддинги: не работают, память будет искать только по словам:", err)
		} else {
			fmt.Println("Эмбеддинги: работают")
		}
	}
	fmt.Println(routerStatus(a.r))
	return err
}
