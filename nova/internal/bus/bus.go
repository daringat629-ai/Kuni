// Package bus turns every input (a chat message, a timer, the console) into one kind of Event.
// The agent subscribes once and does not care where an event came from, so new channels and
// several personas need no change in the agent.
package bus

import (
	"context"
	"sync"
	"time"
)

// Event is one thing that happened and may need an answer.
type Event struct {
	Kind    string // "message", "timer", "system"
	Channel string // "telegram", "console", ...
	Persona string // which persona should handle it; empty = default
	ChatID  string
	UserID  string
	User    string // display name
	Text    string
	At      time.Time
	// Reply sends text back to the same chat. Set by the channel that produced the event.
	Reply func(ctx context.Context, text string) error `json:"-"`
	// Delta, if set, receives the answer piece by piece as the model writes it (console streaming).
	Delta func(string) `json:"-"`
}

// Bus is a small fan-out queue. Publish never blocks the producer for long: when the buffer
// is full the oldest pending event of that subscriber is dropped and counted.
type Bus struct {
	mu      sync.Mutex
	subs    []chan Event
	dropped int
}

func New() *Bus { return &Bus{} }

// Subscribe returns a channel of events with the given buffer.
func (b *Bus) Subscribe(buf int) <-chan Event {
	ch := make(chan Event, buf)
	b.mu.Lock()
	b.subs = append(b.subs, ch)
	b.mu.Unlock()
	return ch
}

// Publish delivers e to every subscriber.
func (b *Bus) Publish(e Event) {
	if e.At.IsZero() {
		e.At = time.Now()
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, ch := range b.subs {
		select {
		case ch <- e:
		default:
			select { // full: drop the oldest, keep the newest
			case <-ch:
				b.dropped++
			default:
			}
			select {
			case ch <- e:
			default:
				b.dropped++
			}
		}
	}
}

// Dropped reports how many events were dropped because a subscriber was too slow.
func (b *Bus) Dropped() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.dropped
}

// Close closes every subscriber channel.
func (b *Bus) Close() {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, ch := range b.subs {
		close(ch)
	}
	b.subs = nil
}
