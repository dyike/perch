package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"sort"
	"strings"

	"github.com/dyike/perch/internal/model/qwen4"
)

type functionSpec struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type toolSpec struct {
	Type     string       `json:"type"`
	Function functionSpec `json:"function"`
}

type functionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type toolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function functionCall `json:"function"`
}

type toolSet struct {
	local    *localLoop
	specs    []toolSpec
	selected string
	required bool
	single   bool
}

var toolName = regexp.MustCompile(`^[a-zA-Z0-9_-]{1,64}$`)

func parseTools(raw []json.RawMessage, choice json.RawMessage, parallel *bool) (toolSet, error) {
	var t toolSet
	t.single = parallel != nil && !*parallel
	mode, selected := "auto", ""
	if len(choice) != 0 && json.Unmarshal(choice, &mode) != nil {
		var pick struct {
			Type, Name string
			Function   functionSpec
		}
		if json.Unmarshal(choice, &pick) != nil || pick.Type != "function" {
			return t, errors.New("expected function tool_choice")
		}
		selected = pick.Name
		if selected == "" {
			selected = pick.Function.Name
		}
		if !toolName.MatchString(selected) {
			return t, errors.New("invalid tool_choice name")
		}
		mode = "required"
		t.selected = selected
	}
	switch mode {
	case "none":
		return t, nil
	case "auto":
	case "required":
		t.required = true
	default:
		return t, errors.New("invalid tool_choice")
	}
	seen := map[string]bool{}
	for _, b := range raw {
		var spec toolSpec
		if json.Unmarshal(b, &spec) != nil || spec.Type != "function" {
			return t, errors.New("only function tools are supported")
		}
		if spec.Function.Name == "" {
			if err := json.Unmarshal(b, &spec.Function); err != nil {
				return t, err
			}
		}
		name := spec.Function.Name
		if !toolName.MatchString(name) || seen[name] {
			return t, errors.New("invalid or duplicate tool name")
		}
		seen[name] = true
		var params map[string]any
		if len(spec.Function.Parameters) > 0 && json.Unmarshal(spec.Function.Parameters, &params) != nil {
			return t, errors.New("expected a parameters object")
		}
		if selected == "" || selected == name {
			t.specs = append(t.specs, spec)
		}
	}
	if t.required && len(t.specs) == 0 {
		return t, errors.New("tool_choice requires a matching function")
	}
	return t, nil
}

func (t toolSet) prompt() qwen4.Message {
	var b strings.Builder
	b.WriteString("# Tools\n\nYou have access to the following functions:\n<tools>\n")
	for _, spec := range t.specs {
		data, _ := json.Marshal(spec)
		b.Write(data)
		b.WriteByte('\n')
	}
	b.WriteString("</tools>\n\nIf you choose to call a function, reply only in this format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_name>\nvalue\n</parameter>\n</function>\n</tool_call>\nUse all required parameters. Never invent a tool result.")
	if t.required {
		b.WriteString("\nYou must call an available function for this request.")
	}
	if t.single {
		b.WriteString("\nCall at most one function.")
	}
	return qwen4.Message{Role: "tools", Content: b.String()}
}

func (c functionCall) render() (string, error) {
	var args map[string]json.RawMessage
	if !toolName.MatchString(c.Name) || json.Unmarshal([]byte(c.Arguments), &args) != nil || args == nil {
		return "", errors.New("expected function name and JSON object arguments")
	}
	keys := make([]string, 0, len(args))
	for k := range args {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var b strings.Builder
	fmt.Fprintf(&b, "<tool_call>\n<function=%s>\n", c.Name)
	for _, k := range keys {
		if !toolName.MatchString(k) {
			return "", errors.New("invalid parameter name")
		}
		value := string(args[k])
		if strings.HasPrefix(value, "\"") {
			if err := json.Unmarshal(args[k], &value); err != nil {
				return "", err
			}
		}
		if invalidDelimiter(value) {
			return "", errors.New("invalid tool argument delimiter")
		}
		fmt.Fprintf(&b, "<parameter=%s>\n%s\n</parameter>\n", k, value)
	}
	b.WriteString("</function>\n</tool_call>")
	return b.String(), nil
}

func invalidDelimiter(value string) bool {
	for _, tag := range []string{"<parameter=", "</parameter>", "<function=", "</function>", "<tool_call>", "</tool_call>"} {
		if strings.Contains(value, tag) {
			return true
		}
	}
	return false
}

func (t toolSet) parseCall(body string) (functionCall, error) {
	var call functionCall
	name, body, ok := strings.Cut(strings.TrimSpace(body), ">")
	name, tag := strings.CutPrefix(name, "<function=")
	body, end := strings.CutSuffix(strings.TrimSpace(body), "</function>")
	if !ok || !tag || !end {
		return call, errors.New("malformed function call")
	}
	var spec *functionSpec
	for i := range t.specs {
		if t.specs[i].Function.Name == name {
			spec = &t.specs[i].Function
			break
		}
	}
	if spec == nil {
		return call, errors.New("model requested an undeclared function")
	}
	var schema struct {
		Properties map[string]struct{ Type any }
		Additional *bool `json:"additionalProperties"`
		Required   []string
	}
	if len(spec.Parameters) > 0 {
		if err := json.Unmarshal(spec.Parameters, &schema); err != nil {
			return call, err
		}
	}
	args := map[string]any{}
	for strings.TrimSpace(body) != "" {
		key, rest, ok := strings.Cut(strings.TrimSpace(body), ">")
		key, tag := strings.CutPrefix(key, "<parameter=")
		value, tail, end := strings.Cut(rest, "</parameter>")
		_, duplicate := args[key]
		if !ok || !tag || !end || duplicate || invalidDelimiter(value) || !toolName.MatchString(key) {
			return call, errors.New("malformed function argument")
		}
		value = strings.TrimSuffix(strings.TrimPrefix(value, "\n"), "\n")
		prop, known := schema.Properties[key]
		if !known && schema.Additional != nil && !*schema.Additional {
			return call, fmt.Errorf("unexpected argument %s", key)
		}
		kind, _ := prop.Type.(string)
		switch kind {
		case "integer", "number", "boolean", "array", "object", "null":
			if !validArgument(value, kind) {
				return call, fmt.Errorf("invalid JSON argument %s", key)
			}
			args[key] = json.RawMessage(value)
		default:
			args[key] = value
		}
		body = tail
	}
	for _, k := range schema.Required {
		if _, ok := args[k]; !ok {
			return call, fmt.Errorf("missing tool argument %s", k)
		}
	}
	data, err := json.Marshal(args)
	return functionCall{Name: name, Arguments: string(data)}, err
}

// Stream ordinary text immediately, holding only possible marker prefixes.
// Never expose partial or unrecognized calls as executable arguments.
func (t toolSet) runOnce(generate generateText, send func(string) error) (qwen4.Result, []functionCall, error) {
	if len(t.specs) == 0 {
		r, err := generate(send)
		return r, nil, err
	}
	const start = "<tool_call>"
	var pending string
	var raw, visible strings.Builder
	emit := func(text string) error {
		if text == "" {
			return nil
		}
		visible.WriteString(text)
		return send(text)
	}
	r, err := generate(func(piece string) error {
		if raw.Len() != 0 {
			raw.WriteString(piece)
			return nil
		}
		pending += piece
		if i := strings.Index(pending, start); i >= 0 {
			raw.WriteString(pending[i:])
			text := pending[:i]
			pending = ""
			return emit(text)
		}
		cut := len(pending)
		// A prefix can start at any '<' in the final marker-length bytes.
		if i := strings.LastIndexByte(pending, '<'); i >= 0 && strings.HasPrefix(start, pending[i:]) {
			cut = i
		}
		text := pending[:cut]
		pending = pending[cut:]
		return emit(text)
	})
	if err != nil {
		return r, nil, err
	}
	if err := emit(pending); err != nil {
		return r, nil, err
	}
	r.Text = visible.String()
	var calls []functionCall
	body := strings.TrimSpace(raw.String())
	for body != "" {
		payload, ok := strings.CutPrefix(body, start)
		block, rest, closed := strings.Cut(payload, "</tool_call>")
		if !closed && !r.Stopped {
			return r, nil, nil
		}
		if !ok || !closed || t.single && len(calls) > 0 {
			return r, nil, errors.New("unexpected tool output")
		}
		call, err := t.parseCall(block)
		if err != nil {
			return r, nil, err
		}
		calls = append(calls, call)
		body = strings.TrimSpace(rest)
	}
	if t.required && len(calls) == 0 && r.Stopped {
		return r, nil, errors.New("model did not return the required function call")
	}
	return r, calls, nil
}

// Keep the original JSON representation, including large integer literals.
func validArgument(value, kind string) bool {
	if !json.Valid([]byte(value)) {
		return false
	}
	value = strings.TrimSpace(value)
	switch kind {
	case "null":
		return value == "null"
	case "boolean":
		return value == "true" || value == "false"
	case "object":
		return value[0] == '{'
	case "array":
		return value[0] == '['
	case "integer":
		if strings.ContainsAny(value, ".eE") {
			return false
		}
	}
	return value[0] == '-' || value[0] >= '0' && value[0] <= '9'
}
