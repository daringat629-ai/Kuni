// Package persona loads a character from a folder. A persona is data, not code: the same core can
// run several personas side by side, each with its own memory folder.
//
//	persona.json  {"name": "...", "timezone": "Europe/Moscow", "owner_name": "..."}
//	character.md  who she is, how she talks
//	rules.md      optional: hard rules (what never to do)
package persona

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type Persona struct {
	ID        string         `json:"-"`
	Name      string         `json:"name"`
	Timezone  string         `json:"timezone"`
	OwnerName string         `json:"owner_name"`
	Character string         `json:"-"`
	Rules     string         `json:"-"`
	Dir       string         `json:"-"`
	Loc       *time.Location `json:"-"`
}

func Load(dir string) (*Persona, error) {
	p := &Persona{Dir: dir, ID: filepath.Base(dir), Name: filepath.Base(dir)}
	b, err := os.ReadFile(filepath.Join(dir, "persona.json"))
	if err == nil {
		if err := json.Unmarshal(b, p); err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	c, err := os.ReadFile(filepath.Join(dir, "character.md"))
	if err != nil {
		return nil, err
	}
	p.Character = strings.TrimSpace(string(c))
	if r, err := os.ReadFile(filepath.Join(dir, "rules.md")); err == nil {
		p.Rules = strings.TrimSpace(string(r))
	}
	p.Loc = time.Local
	if p.Timezone != "" {
		if l, err := time.LoadLocation(p.Timezone); err == nil {
			p.Loc = l
		}
	}
	return p, nil
}
