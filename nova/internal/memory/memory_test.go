package memory

import (
	"context"
	"testing"
	"time"
)

func TestFactReplacesSameKey(t *testing.T) {
	m, err := Open(t.TempDir(), nil)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	m.Remember(ctx, Fact{Subject: "u1", Key: "Job", Text: "бариста"})
	m.Remember(ctx, Fact{Subject: "u1", Key: "job", Text: "программист"})
	fs := m.FactsAbout("u1")
	if len(fs) != 1 || fs[0].Text != "программист" || len(fs[0].History) != 1 {
		t.Fatalf("facts=%+v", fs)
	}
}

func TestSearchFindsWordForms(t *testing.T) {
	dir := t.TempDir()
	m, _ := Open(dir, nil)
	ctx := context.Background()
	m.Remember(ctx, Fact{Subject: "u1", Key: "city", Text: "Живёт в Казани с ноября"})
	m.Remember(ctx, Fact{Subject: "u1", Key: "pet", Text: "Есть кошка Муся"})
	m.AddEpisode(ctx, Episode{ChatID: "c", Text: "Обсуждали поездку в Сочи летом", Importance: 0.4})
	hits := m.Search(ctx, "переезд в Казань", "", 2)
	if len(hits) == 0 || hits[0].Fact == nil || hits[0].Fact.Key != "city" {
		t.Fatalf("hits=%+v", hits)
	}
	// persisted
	m2, _ := Open(dir, nil)
	if f, e, _ := m2.Stats(); f != 2 || e != 1 {
		t.Fatalf("reload facts=%d episodes=%d", f, e)
	}
}

type vecEmb map[string][]float64

func (v vecEmb) Embed(ctx context.Context, in []string) ([][]float64, error) {
	out := make([][]float64, len(in))
	for i, s := range in {
		out[i] = []float64{0, 0, 1}
		for k, vec := range v {
			if len(s) >= len(k) && contains(s, k) {
				out[i] = vec
			}
		}
	}
	return out, nil
}

func contains(s, sub string) bool {
	return len(sub) > 0 && (len(s) >= len(sub)) && (indexOf(s, sub) >= 0)
}
func indexOf(s, sub string) int {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return i
		}
	}
	return -1
}

func TestSemanticHitWithoutSharedWords(t *testing.T) {
	emb := vecEmb{"собак": {1, 0, 0}, "пёс": {1, 0, 0}, "машин": {0, 1, 0}}
	m, _ := Open(t.TempDir(), emb)
	ctx := context.Background()
	m.Remember(ctx, Fact{Subject: "u", Key: "pet", Text: "У него собака Рекс"})
	m.Remember(ctx, Fact{Subject: "u", Key: "car", Text: "Ездит на машине"})
	hits := m.Search(ctx, "как зовут пёс", "", 1)
	if len(hits) != 1 || hits[0].Fact.Key != "pet" {
		t.Fatalf("hits=%+v", hits)
	}
}

func TestDialogKeepsLastN(t *testing.T) {
	m, _ := Open(t.TempDir(), nil)
	m.dialogN = 3
	for i := 0; i < 5; i++ {
		m.AddLine("c", Line{Role: "user", Text: string(rune('a' + i)), At: time.Now()})
	}
	d := m.Dialog("c")
	if len(d) != 3 || d[0].Text != "c" {
		t.Fatalf("dialog=%+v", d)
	}
}
