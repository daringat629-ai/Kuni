package telegram

import (
	"strings"
	"testing"
	"unicode/utf8"
)

func TestSplit(t *testing.T) {
	text := strings.Repeat("абв где\n", 1500)
	parts := Split(text, 4000)
	if len(parts) < 3 {
		t.Fatalf("parts=%d", len(parts))
	}
	for _, p := range parts {
		if utf8.RuneCountInString(p) > 4000 || !utf8.ValidString(p) {
			t.Fatal("bad part")
		}
	}
	if Split("коротко", 4000)[0] != "коротко" {
		t.Fatal("short text changed")
	}
}
