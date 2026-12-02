// Package config reads nova.json. Secrets stay in the environment: "${NAME}" and "${NAME:-default}"
// in any string value are expanded when the file is read, so the file itself never holds a key.
package config

import (
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
)

// Provider is one OpenAI-compatible endpoint.
type Provider struct {
	Name    string `json:"name"`
	BaseURL string `json:"base_url"`
	APIKey  string `json:"api_key"`
	// Prices in dollars per million tokens, per model (model -> [input, output]). "*" matches any model.
	Prices map[string][2]float64 `json:"prices,omitempty"`
	// TimeoutSecs per request; 0 = 90.
	TimeoutSecs int `json:"timeout_secs,omitempty"`
}

// Target is one step of a role's fallback chain.
type Target struct {
	Provider string `json:"provider"`
	Model    string `json:"model"`
}

type Telegram struct {
	Token   string   `json:"token"`
	OwnerID string   `json:"owner_id"`
	Allow   []string `json:"allow,omitempty"` // user ids allowed to talk; empty = owner only
}

type Config struct {
	DataDir   string     `json:"data_dir"`
	Persona   string     `json:"persona"`
	Providers []Provider `json:"providers"`
	// Roles: "reply" (what the persona says), "light" (fact extraction, summaries), "embed" (vectors).
	Roles          map[string][]Target `json:"roles"`
	ContextTokens  int                 `json:"context_tokens"`
	ReplyTokens    int                 `json:"reply_tokens"`
	MaxRounds      int                 `json:"max_rounds"`
	DailyBudgetUSD float64             `json:"daily_budget_usd"`
	Telegram       Telegram            `json:"telegram"`
	LogLevel       string              `json:"log_level"`
}

var envRe = regexp.MustCompile(`\$\{([A-Za-z_][A-Za-z0-9_]*)(:-([^}]*))?\}`)

// Expand replaces ${NAME} and ${NAME:-default} with environment values.
func Expand(s string) string {
	return envRe.ReplaceAllStringFunc(s, func(m string) string {
		p := envRe.FindStringSubmatch(m)
		if v, ok := os.LookupEnv(p[1]); ok && v != "" {
			return v
		}
		return p[3]
	})
}

// Default returns a config that works with one OpenAI-compatible key in OPENAI_API_KEY.
func Default() Config {
	return Config{
		DataDir: "data",
		Persona: "personas/nova",
		Providers: []Provider{{
			Name: "main", BaseURL: "${OPENAI_BASE_URL:-https://api.openai.com/v1}", APIKey: "${OPENAI_API_KEY}",
		}},
		Roles: map[string][]Target{
			"reply": {{Provider: "main", Model: "${NOVA_MODEL:-gpt-4o-mini}"}},
			"light": {{Provider: "main", Model: "${NOVA_LIGHT_MODEL:-gpt-4o-mini}"}},
			"embed": {{Provider: "main", Model: "${NOVA_EMBED_MODEL:-text-embedding-3-small}"}},
		},
		ContextTokens:  12000,
		ReplyTokens:    800,
		MaxRounds:      6,
		DailyBudgetUSD: 2,
		Telegram:       Telegram{Token: "${TELEGRAM_BOT_TOKEN}", OwnerID: "${NOVA_OWNER_ID}"},
		LogLevel:       "info",
	}
}

// Load reads path over the defaults. A missing file means "defaults only".
func Load(path string) (Config, error) {
	c := Default()
	if path != "" {
		b, err := os.ReadFile(path)
		switch {
		case err == nil:
			// "roles" in the file replaces the default roles instead of merging with them.
			var keys map[string]json.RawMessage
			if json.Unmarshal(b, &keys) == nil {
				if _, ok := keys["roles"]; ok {
					c.Roles = nil
				}
			}
			dec := json.NewDecoder(strings.NewReader(string(b)))
			dec.DisallowUnknownFields()
			if err := dec.Decode(&c); err != nil {
				return c, fmt.Errorf("%s: %w", path, err)
			}
		case !os.IsNotExist(err):
			return c, err
		}
	}
	c.expand()
	return c, c.Validate()
}

func (c *Config) expand() {
	c.DataDir = Expand(c.DataDir)
	c.Persona = Expand(c.Persona)
	for i := range c.Providers {
		p := &c.Providers[i]
		p.BaseURL = strings.TrimRight(Expand(p.BaseURL), "/")
		p.APIKey = Expand(p.APIKey)
	}
	for role, ts := range c.Roles {
		for i := range ts {
			ts[i].Model = Expand(ts[i].Model)
			ts[i].Provider = Expand(ts[i].Provider)
		}
		c.Roles[role] = ts
	}
	c.Telegram.Token = Expand(c.Telegram.Token)
	c.Telegram.OwnerID = Expand(c.Telegram.OwnerID)
}

// Validate checks that every role points at a known provider and limits are sane.
func (c *Config) Validate() error {
	names := map[string]bool{}
	for _, p := range c.Providers {
		if p.Name == "" || p.BaseURL == "" {
			return fmt.Errorf("provider needs name and base_url")
		}
		if names[p.Name] {
			return fmt.Errorf("provider %q listed twice", p.Name)
		}
		names[p.Name] = true
	}
	if len(c.Roles["reply"]) == 0 {
		return fmt.Errorf("role \"reply\" needs at least one target")
	}
	for role, ts := range c.Roles {
		for _, t := range ts {
			if !names[t.Provider] {
				return fmt.Errorf("role %q: unknown provider %q", role, t.Provider)
			}
			if t.Model == "" {
				return fmt.Errorf("role %q: empty model", role)
			}
		}
	}
	if c.ContextTokens < 2000 {
		c.ContextTokens = 2000
	}
	if c.ReplyTokens <= 0 {
		c.ReplyTokens = 800
	}
	if c.MaxRounds <= 0 || c.MaxRounds > 20 {
		c.MaxRounds = 6
	}
	return nil
}
