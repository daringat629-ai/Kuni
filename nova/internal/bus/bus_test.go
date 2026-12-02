package bus

import "testing"

func TestDropOldestWhenFull(t *testing.T) {
	b := New()
	ch := b.Subscribe(2)
	for _, s := range []string{"1", "2", "3"} {
		b.Publish(Event{Text: s})
	}
	if (<-ch).Text != "2" || (<-ch).Text != "3" || b.Dropped() != 1 {
		t.Fatal("oldest should be dropped")
	}
}
