// Package llm is a small OpenAI-compatible client: chat completions (plain and streamed) and embeddings.
package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"
)

type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Name       string     `json:"name,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// MarshalJSON keeps "content" even when empty except for assistant tool-call messages, where some
// providers reject an empty string.
func (m Message) MarshalJSON() ([]byte, error) {
	type alias Message
	if m.Role == "assistant" && m.Content == "" && len(m.ToolCalls) > 0 {
		return json.Marshal(struct {
			alias
			Content *string `json:"content"`
		}{alias(m), nil})
	}
	return json.Marshal(alias(m))
}

type Tool struct {
	Type     string       `json:"type"`
	Function ToolFunction `json:"function"`
}

type ToolFunction struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type Request struct {
	Model       string    `json:"model"`
	Messages    []Message `json:"messages"`
	Tools       []Tool    `json:"tools,omitempty"`
	MaxTokens   int       `json:"max_tokens,omitempty"`
	Temperature *float64  `json:"temperature,omitempty"`
	Stream      bool      `json:"stream,omitempty"`
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	CachedTokens     int `json:"-"`
}

type Response struct {
	Message Message
	Usage   Usage
	Model   string
}

// APIError is a non-2xx answer from the provider.
type APIError struct {
	Status     int
	Body       string
	RetryAfter time.Duration
}

func (e *APIError) Error() string {
	b := e.Body
	if len(b) > 300 {
		b = b[:300] + "…"
	}
	return fmt.Sprintf("llm: HTTP %d: %s", e.Status, b)
}

// Permanent reports whether retrying the same request on the same provider is pointless
// (bad request, bad key). 402/429/5xx and network errors are worth trying elsewhere or later.
func Permanent(err error) bool {
	var ae *APIError
	if errors.As(err, &ae) {
		return ae.Status == 400 || ae.Status == 404 || ae.Status == 422
	}
	return false
}

type Client struct {
	BaseURL string
	APIKey  string
	HTTP    *http.Client
}

func New(baseURL, key string, timeout time.Duration) *Client {
	if timeout <= 0 {
		timeout = 90 * time.Second
	}
	return &Client{BaseURL: strings.TrimRight(baseURL, "/"), APIKey: key, HTTP: &http.Client{Timeout: timeout}}
}

func (c *Client) post(ctx context.Context, path string, body any) (*http.Response, error) {
	b, err := json.Marshal(body)
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", c.BaseURL+path, bytes.NewReader(b))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
	resp, err := c.HTTP.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode/100 != 2 {
		defer resp.Body.Close()
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		ae := &APIError{Status: resp.StatusCode, Body: string(body)}
		if s, err := strconv.Atoi(resp.Header.Get("Retry-After")); err == nil {
			ae.RetryAfter = time.Duration(s) * time.Second
		}
		return nil, ae
	}
	return resp, nil
}

type chatResp struct {
	Model   string `json:"model"`
	Choices []struct {
		Message Message `json:"message"`
		Delta   Message `json:"delta"`
	} `json:"choices"`
	Usage *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails *struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
}

func (r *chatResp) usage() Usage {
	if r.Usage == nil {
		return Usage{}
	}
	u := Usage{PromptTokens: r.Usage.PromptTokens, CompletionTokens: r.Usage.CompletionTokens}
	if r.Usage.PromptTokensDetails != nil {
		u.CachedTokens = r.Usage.PromptTokensDetails.CachedTokens
	}
	return u
}

// Chat sends one request. If onDelta is set, the answer is streamed and onDelta gets each text piece
// as it arrives (the first word reaches the user sooner); the full message is still returned.
func (c *Client) Chat(ctx context.Context, req Request, onDelta func(string)) (Response, error) {
	if onDelta == nil {
		req.Stream = false
		resp, err := c.post(ctx, "/chat/completions", req)
		if err != nil {
			return Response{}, err
		}
		defer resp.Body.Close()
		var cr chatResp
		if err := json.NewDecoder(resp.Body).Decode(&cr); err != nil {
			return Response{}, fmt.Errorf("llm: decode: %w", err)
		}
		if len(cr.Choices) == 0 {
			return Response{}, fmt.Errorf("llm: empty choices")
		}
		m := cr.Choices[0].Message
		m.Role = "assistant"
		return Response{Message: m, Usage: cr.usage(), Model: cr.Model}, nil
	}
	req.Stream = true
	body := struct {
		Request
		StreamOptions map[string]bool `json:"stream_options"`
	}{req, map[string]bool{"include_usage": true}}
	resp, err := c.post(ctx, "/chat/completions", body)
	if err != nil {
		return Response{}, err
	}
	defer resp.Body.Close()
	return readStream(resp.Body, onDelta)
}

func readStream(r io.Reader, onDelta func(string)) (Response, error) {
	out := Response{Message: Message{Role: "assistant"}}
	var text strings.Builder
	calls := map[int]*ToolCall{}
	order := []int{}
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var chunk struct {
			chatResp
			Choices []struct {
				Delta struct {
					Content   string `json:"content"`
					ToolCalls []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if chunk.Model != "" {
			out.Model = chunk.Model
		}
		if chunk.Usage != nil {
			out.Usage = chunk.chatResp.usage()
		}
		for _, ch := range chunk.Choices {
			if ch.Delta.Content != "" {
				text.WriteString(ch.Delta.Content)
				onDelta(ch.Delta.Content)
			}
			for _, tc := range ch.Delta.ToolCalls {
				c, ok := calls[tc.Index]
				if !ok {
					c = &ToolCall{Type: "function"}
					calls[tc.Index] = c
					order = append(order, tc.Index)
				}
				if tc.ID != "" {
					c.ID = tc.ID
				}
				c.Function.Name += tc.Function.Name
				c.Function.Arguments += tc.Function.Arguments
			}
		}
	}
	if err := sc.Err(); err != nil {
		return out, fmt.Errorf("llm: stream: %w", err)
	}
	out.Message.Content = text.String()
	for _, i := range order {
		out.Message.ToolCalls = append(out.Message.ToolCalls, *calls[i])
	}
	return out, nil
}

// Embed returns one vector per input.
func (c *Client) Embed(ctx context.Context, model string, inputs []string) ([][]float64, Usage, error) {
	resp, err := c.post(ctx, "/embeddings", map[string]any{"model": model, "input": inputs})
	if err != nil {
		return nil, Usage{}, err
	}
	defer resp.Body.Close()
	var er struct {
		Data []struct {
			Index     int       `json:"index"`
			Embedding []float64 `json:"embedding"`
		} `json:"data"`
		Usage struct {
			PromptTokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, Usage{}, err
	}
	out := make([][]float64, len(inputs))
	for _, d := range er.Data {
		if d.Index >= 0 && d.Index < len(out) {
			out[d.Index] = d.Embedding
		}
	}
	return out, Usage{PromptTokens: er.Usage.PromptTokens}, nil
}
