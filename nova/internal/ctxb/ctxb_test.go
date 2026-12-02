package ctxb

import (
	"strings"
	"testing"
)

func TestPriorityAndStableOrder(t *testing.T) {
	big := strings.Repeat("слово ", 2000)
	res := Build([]Block{
		{Name: "dialog", Text: big, Priority: 80, Min: 100, CutFromStart: true},
		{Name: "character", Text: "Ты Нова.", Priority: 100, Stable: true},
		{Name: "junk", Text: strings.Repeat("x", 4000), Priority: 1},
	}, 600)
	if res.Tokens > 600 {
		t.Fatalf("over budget: %d", res.Tokens)
	}
	if !strings.HasPrefix(res.Text, "<character>") {
		t.Fatalf("stable block not first: %.40q", res.Text)
	}
	var dialog, junk Placed
	for _, b := range res.Blocks {
		switch b.Name {
		case "dialog":
			dialog = b
		case "junk":
			junk = b
		}
	}
	if !dialog.Cut || dialog.Dropped {
		t.Fatalf("dialog should be cut, not dropped: %+v", dialog)
	}
	if !junk.Dropped {
		t.Fatalf("low priority block should be dropped: %+v", junk)
	}
}

func TestCutFromStartKeepsNewest(t *testing.T) {
	var lines []string
	for i := 0; i < 200; i++ {
		lines = append(lines, "line number "+strings.Repeat("a", i%7)+string(rune('A'+i%26)))
	}
	lines = append(lines, "NEWEST")
	res := Build([]Block{{Name: "d", Text: strings.Join(lines, "\n"), Priority: 1, Min: 50, CutFromStart: true}}, 120)
	if !strings.Contains(res.Text, "NEWEST") {
		t.Fatal("newest line lost")
	}
}

func TestTokensCyrillicHeavier(t *testing.T) {
	if Tokens("привет мир как дела") <= Tokens("hello world how are") {
		t.Fatal("cyrillic should count as more tokens than the same length of latin")
	}
}
