// Package telegram connects a Bot API bot to the bus: incoming messages become events, replies go
// back to the same chat. The token never appears in errors or logs.
package telegram

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"nova/internal/bus"
)

type Bot struct {
	token   string
	base    string
	http    *http.Client
	allow   map[string]bool
	persona string
	log     *slog.Logger
}

// New makes a bot. allow lists user ids that may talk; empty = anyone who is in owner (if set).
func New(token, owner string, allow []string, persona string, log *slog.Logger) *Bot {
	if log == nil {
		log = slog.Default()
	}
	m := map[string]bool{}
	if owner != "" {
		m[owner] = true
	}
	for _, a := range allow {
		m[a] = true
	}
	return &Bot{token: token, base: "https://api.telegram.org", http: &http.Client{Timeout: 70 * time.Second}, allow: m, persona: persona, log: log}
}

type apiErr struct {
	method string
	code   int
	desc   string
	retry  int
}

func (e *apiErr) Error() string { return fmt.Sprintf("telegram %s: %d %s", e.method, e.code, e.desc) }

func (b *Bot) call(ctx context.Context, method string, params any, out any) error {
	body, _ := json.Marshal(params)
	req, err := http.NewRequestWithContext(ctx, "POST", b.base+"/bot"+b.token+"/"+method, bytes.NewReader(body))
	if err != nil {
		return fmt.Errorf("telegram %s: bad request", method)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := b.http.Do(req)
	if err != nil {
		// net/http errors include the URL, which includes the token: strip it.
		return fmt.Errorf("telegram %s: %s", method, strings.ReplaceAll(err.Error(), b.token, "***"))
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	var env struct {
		OK          bool            `json:"ok"`
		Result      json.RawMessage `json:"result"`
		ErrorCode   int             `json:"error_code"`
		Description string          `json:"description"`
		Parameters  struct {
			RetryAfter int `json:"retry_after"`
		} `json:"parameters"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		return fmt.Errorf("telegram %s: HTTP %d", method, resp.StatusCode)
	}
	if !env.OK {
		return &apiErr{method, env.ErrorCode, env.Description, env.Parameters.RetryAfter}
	}
	if out != nil {
		return json.Unmarshal(env.Result, out)
	}
	return nil
}

type update struct {
	UpdateID int64 `json:"update_id"`
	Message  *struct {
		MessageID int64 `json:"message_id"`
		From      struct {
			ID        int64  `json:"id"`
			FirstName string `json:"first_name"`
			Username  string `json:"username"`
		} `json:"from"`
		Chat struct {
			ID   int64  `json:"id"`
			Type string `json:"type"`
		} `json:"chat"`
		Text    string `json:"text"`
		Caption string `json:"caption"`
	} `json:"message"`
}

// Run polls updates and publishes them until ctx ends.
func (b *Bot) Run(ctx context.Context, out *bus.Bus) error {
	var me struct {
		Username string `json:"username"`
	}
	if err := b.call(ctx, "getMe", map[string]any{}, &me); err != nil {
		return err
	}
	b.log.Info("telegram bot connected", "bot", me.Username)
	var offset int64
	backoff := time.Second
	for ctx.Err() == nil {
		var ups []update
		err := b.call(ctx, "getUpdates", map[string]any{"offset": offset, "timeout": 50, "allowed_updates": []string{"message"}}, &ups)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			b.log.Warn("getUpdates failed", "err", err, "retry_in", backoff)
			select {
			case <-time.After(backoff):
			case <-ctx.Done():
				return nil
			}
			backoff = min(backoff*2, time.Minute)
			continue
		}
		backoff = time.Second
		for _, u := range ups {
			offset = u.UpdateID + 1
			m := u.Message
			if m == nil {
				continue
			}
			text := m.Text
			if text == "" {
				text = m.Caption
			}
			if text == "" {
				continue
			}
			uid := strconv.FormatInt(m.From.ID, 10)
			if len(b.allow) > 0 && !b.allow[uid] {
				b.log.Info("ignored message from unknown user", "user", uid)
				continue
			}
			chatID := m.Chat.ID
			out.Publish(bus.Event{
				Kind: "message", Channel: "telegram", Persona: b.persona,
				ChatID: "tg:" + strconv.FormatInt(chatID, 10), UserID: uid, User: m.From.FirstName, Text: text,
				Reply: func(ctx context.Context, s string) error { return b.Send(ctx, chatID, s) },
			})
			_ = b.call(ctx, "sendChatAction", map[string]any{"chat_id": chatID, "action": "typing"}, nil)
		}
	}
	return nil
}

// Send sends text, split into Telegram-sized pieces, waiting out flood limits.
func (b *Bot) Send(ctx context.Context, chatID int64, text string) error {
	for _, part := range Split(text, 4000) {
		for attempt := 0; ; attempt++ {
			err := b.call(ctx, "sendMessage", map[string]any{"chat_id": chatID, "text": part}, nil)
			ae, ok := err.(*apiErr)
			if ok && ae.retry > 0 && attempt < 3 {
				select {
				case <-time.After(time.Duration(ae.retry) * time.Second):
					continue
				case <-ctx.Done():
					return ctx.Err()
				}
			}
			if err != nil {
				return err
			}
			break
		}
	}
	return nil
}

// Split cuts text into pieces of at most n runes, preferring paragraph and line breaks.
func Split(text string, n int) []string {
	var out []string
	for utf8.RuneCountInString(text) > n {
		r := []rune(text)
		cut := string(r[:n])
		i := strings.LastIndex(cut, "\n\n")
		if i < len(cut)/2 {
			i = strings.LastIndex(cut, "\n")
		}
		if i < len(cut)/2 {
			i = strings.LastIndex(cut, " ")
		}
		if i <= 0 {
			i = len(cut)
		}
		out = append(out, strings.TrimSpace(cut[:i]))
		text = strings.TrimSpace(text[i:])
	}
	if strings.TrimSpace(text) != "" {
		out = append(out, text)
	}
	return out
}
