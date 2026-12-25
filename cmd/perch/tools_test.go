package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"strings"
	"testing"

	"github.com/dyike/perch/internal/model/qwen4"
)

const weatherTool = `{"type":"function","name":"weather","parameters":{"type":"object","required":["city"],"properties":{"city":{"type":"string"},"days":{"type":"integer"}},"additionalProperties":false}}`
const weatherXML = "<tool_call>\n<function=weather>\n<parameter=city>\n北京\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"

type toolModel struct {
	fakeChat
	raw string
}

func (m *toolModel) Generate(_ []int, _ int, emit func(string) error) (qwen4.Result, error) {
	for i := range len(m.raw) {
		if err := emit(m.raw[i : i+1]); err != nil {
			return qwen4.Result{}, err
		}
	}
	return qwen4.Result{Stopped: true}, nil
}

func TestToolStreams(t *testing.T) {
	h := api(flashModelName, &toolModel{raw: weatherXML}, 256, 512)
	for _, tc := range []struct{ path, fields, expected string }{
		{"chat/completions", `"messages":[{"role":"user","content":"天气"}],"tools":[{"type":"function","function":` + weatherTool + `}]`, `"finish_reason":"tool_calls"`},
		{"responses", `"input":"天气","tools":[` + weatherTool + `],"tool_choice":{"type":"function","name":"weather"}`, "event: response.function_call_arguments.done"},
	} {
		w := postText(h, tc.path, `{"model":"flash-next",`+tc.fields+`}`)
		body := w.Body.String()
		if w.Code != 200 || !strings.Contains(body, tc.expected) || !strings.Contains(body, `{\"city\":\"北京\",\"days\":2}`) || strings.Contains(body, "tool_call>") || strings.Contains(body, "response.output_text.delta") {
			t.Fatal(body)
		}
	}
}

func TestToolValidation(t *testing.T) {
	tools, err := parseTools([]json.RawMessage{json.RawMessage(weatherTool)}, json.RawMessage(`"auto"`), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{
		strings.Replace(weatherXML, "weather", "unknown", 1),
		strings.Replace(weatherXML, "days", "typo", 1),
		strings.Replace(weatherXML, "2", "true", 1),
		strings.Replace(weatherXML, "2", "2.2", 1),
		strings.Replace(weatherXML, "</parameter>", "", 1),
	} {
		_, calls, err := tools.run(func(send func(string) error) (qwen4.Result, error) { return qwen4.Result{Stopped: true}, send(bad) }, func(string) error { return nil })
		if err == nil || len(calls) != 0 {
			t.Fatal(bad)
		}
	}
	_, calls, err := tools.run(func(send func(string) error) (qwen4.Result, error) {
		return qwen4.Result{}, send("<tool_call>\n<function=weather>")
	}, func(string) error { return nil })
	if err != nil || len(calls) != 0 {
		t.Fatal(calls, err)
	}
}

func TestParallelToolHistory(t *testing.T) {
	const history = `{"input":[{"type":"function_call","name":"weather","arguments":"{}","call_id":"a"},{"type":"function_call","name":"weather","arguments":"{}","call_id":"b"},{"type":"function_call_output","call_id":"b","output":"second"},{"type":"function_call_output","call_id":"a","output":"first"}]}`
	var req textRequest
	if err := json.Unmarshal([]byte(history), &req); err != nil {
		t.Fatal(err)
	}
	messages, _, err := req.parse(true, 64)
	if err != nil || len(messages) != 4 || messages[2].Content != "first" || messages[3].Content != "second" {
		t.Fatal(messages, err)
	}
	if err := json.Unmarshal([]byte(strings.Replace(history, `"b","output"`, `"invalid","output"`, 1)), &req); err != nil {
		t.Fatal(err)
	}
	if _, _, err := req.parse(true, 64); err == nil {
		t.Fatal("accepted unknown call id")
	}
}

func TestInlineImages(t *testing.T) {
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewRGBA(image.Rect(0, 0, 40, 24))); err != nil {
		t.Fatal(err)
	}
	url := "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
	for _, raw := range []string{
		`[{"type":"image_url","image_url":{"url":"` + url + `"}},{"type":"text","text":"颜色"}]`,
		`[{"type":"input_image","image_url":"` + url + `"},{"type":"input_text","text":"颜色"}]`,
	} {
		var req textRequest
		text, err := req.textContent([]byte(raw), "user")
		if err != nil || text != qwen4.ImageMarker+"颜色" || len(req.images) != 1 {
			t.Fatal(text, err)
		}
	}
	for _, bad := range []string{"file:///dev/null", "https://example.com/a.png", "data:image/jpeg;base64,@@", "data:image/jpeg;base64,AA=="} {
		var req textRequest
		raw, _ := json.Marshal([]object{{"type": "input_image", "image_url": bad}})
		if _, err := req.textContent(raw, "user"); err == nil {
			t.Fatal(bad)
		}
	}
}
