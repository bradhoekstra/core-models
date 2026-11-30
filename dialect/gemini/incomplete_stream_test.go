// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package gemini_test

import (
	"context"
	"errors"
	"net/http"
	"testing"

	"github.com/go-steer/core-models/dialect/gemini"
	"github.com/go-steer/core-models/llm"
)

// TestAStreamCutBeforeItsFinishEndsInErrIncompleteStream: a stream that
// carries content and then ends, with no error, before any chunk gives a
// finish reason ends in ErrIncompleteStream, and the aggregate an agent
// loop would record as the whole answer is not yielded. A stream that
// finishes, and a cut unary answer, are unchanged.
func TestAStreamCutBeforeItsFinishEndsInErrIncompleteStream(t *testing.T) {
	const part = `{"candidates":[{"content":{"role":"model","parts":[{"text":"the pod is "}]}}]}`
	const done = `{"candidates":[{"content":{"role":"model","parts":[{"text":"crashlooping"}]},"finishReason":"STOP"}]}`

	t.Run("cut", func(t *testing.T) {
		s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){sse(part)}}
		m := apiClient(t, s, gemini.Options{}).Model("gemini-3.6-flash")
		out, err := collect(t, m, context.Background(), userReq("why?"), true)
		if !errors.Is(err, gemini.ErrIncompleteStream) {
			t.Fatalf("err %v, want ErrIncompleteStream", err)
		}
		if !gemini.IsTransient(err) {
			t.Error("IsTransient refused ErrIncompleteStream")
		}
		for _, r := range out {
			if r != nil && !r.Partial {
				t.Errorf("a complete answer was yielded from a cut stream: %+v", r)
			}
		}
		if len(out) != 1 {
			t.Errorf("%d responses, want the 1 partial chunk", len(out))
		}
		if s.count() != 1 {
			t.Errorf("%d calls, want 1: a cut stream that carried content is not retried here", s.count())
		}
	})
	t.Run("unspecified", func(t *testing.T) {
		// FINISH_REASON_UNSPECIFIED is the enum's zero: on a chunk with
		// parts, or on one without, it is not a finish.
		const withParts = `{"candidates":[{"content":{"role":"model","parts":[{"text":"the pod is "}]},"finishReason":"FINISH_REASON_UNSPECIFIED"}]}`
		const bare = `{"candidates":[{"finishReason":"FINISH_REASON_UNSPECIFIED"}]}`
		for name, chunks := range map[string][]string{"with parts": {withParts}, "bare": {part, bare}} {
			s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){sse(chunks...)}}
			m := apiClient(t, s, gemini.Options{}).Model("gemini-3.6-flash")
			if _, err := collect(t, m, context.Background(), userReq("why?"), true); !errors.Is(err, gemini.ErrIncompleteStream) {
				t.Errorf("%s: err %v, want ErrIncompleteStream", name, err)
			}
		}
	})
	t.Run("blocked", func(t *testing.T) {
		const blocked = `{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"blocked"}}`
		s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){sse(blocked)}}
		m := apiClient(t, s, gemini.Options{}).Model("gemini-3.6-flash")
		out, err := collect(t, m, context.Background(), userReq("why?"), true)
		if err != nil {
			t.Fatalf("err %v, want a blocked prompt to end without one", err)
		}
		var final *llm.Response
		for _, r := range out {
			if r != nil && !r.Partial {
				final = r
			}
		}
		if final == nil || final.ErrorCode != "SAFETY" {
			t.Errorf("final %+v, want a complete response with ErrorCode SAFETY", final)
		}
	})
	t.Run("finish message", func(t *testing.T) {
		// A finish message alone, with no reason, still ends the stream.
		// On Vertex AI: genai's Developer API converter drops finishMessage.
		const message = `{"candidates":[{"finishMessage":"the model stopped"}]}`
		s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){sse(part, message)}}
		m := vertexClient(t, s, gemini.BuiltinTools{}).Model("gemini-3.6-flash")
		if _, err := collect(t, m, context.Background(), userReq("why?"), true); err != nil {
			t.Errorf("err %v, want none", err)
		}
	})
	t.Run("finished", func(t *testing.T) {
		s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){sse(part, done)}}
		m := apiClient(t, s, gemini.Options{}).Model("gemini-3.6-flash")
		out, err := collect(t, m, context.Background(), userReq("why?"), true)
		if err != nil {
			t.Fatal(err)
		}
		var final int
		for _, r := range out {
			if r != nil && !r.Partial {
				final++
			}
		}
		if final != 1 {
			t.Errorf("%d complete answers, want 1", final)
		}
	})
	t.Run("unary", func(t *testing.T) {
		s := &server{steps: []func(_ http.ResponseWriter, _ *http.Request){jsonReply(200, part)}}
		m := apiClient(t, s, gemini.Options{}).Model("gemini-3.6-flash")
		out, err := collect(t, m, context.Background(), userReq("why?"), false)
		if err != nil {
			t.Fatalf("err %v, want a unary answer with no finish reason to pass through", err)
		}
		if len(out) != 1 {
			t.Errorf("%d responses, want 1", len(out))
		}
	})
}
