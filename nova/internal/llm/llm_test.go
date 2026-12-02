package llm

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestStreamTextAndToolCalls(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer k" {
			w.WriteHeader(401)
			return
		}
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"При"}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"choices":[{"delta":{"content":"вет"}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"now","arguments":"{"}}]}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}`+"\n\n")
		fmt.Fprint(w, `data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":4}}}`+"\n\n")
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	c := New(srv.URL, "k", 0)
	var pieces []string
	res, err := c.Chat(context.Background(), Request{Model: "m"}, func(s string) { pieces = append(pieces, s) })
	if err != nil {
		t.Fatal(err)
	}
	if res.Message.Content != "Привет" || strings.Join(pieces, "|") != "При|вет" {
		t.Fatalf("content=%q pieces=%v", res.Message.Content, pieces)
	}
	if len(res.Message.ToolCalls) != 1 || res.Message.ToolCalls[0].Function.Arguments != "{}" {
		t.Fatalf("tool calls=%+v", res.Message.ToolCalls)
	}
	if res.Usage.CachedTokens != 4 || res.Usage.PromptTokens != 10 {
		t.Fatalf("usage=%+v", res.Usage)
	}
}

func TestAPIErrorRetryAfter(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "7")
		w.WriteHeader(429)
		fmt.Fprint(w, "slow down")
	}))
	defer srv.Close()
	_, err := New(srv.URL, "", 0).Chat(context.Background(), Request{}, nil)
	var ae *APIError
	if !errors.As(err, &ae) || ae.Status != 429 || ae.RetryAfter.Seconds() != 7 || Permanent(err) {
		t.Fatalf("err=%v", err)
	}
}

func TestAssistantToolCallContentNull(t *testing.T) {
	m := Message{Role: "assistant", ToolCalls: []ToolCall{{ID: "1"}}}
	b, _ := m.MarshalJSON()
	if !strings.Contains(string(b), `"content":null`) {
		t.Fatalf("%s", b)
	}
}
