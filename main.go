package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

type ToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type ChatReq struct {
	Model    string    `json:"model"`
	Messages []Message `json:"messages"`
	Tools    []any     `json:"tools"`
}

type ChatResp struct {
	Choices []struct {
		Message      Message `json:"message"`
		FinishReason string  `json:"finish_reason"`
	} `json:"choices"`
	Usage map[string]any `json:"usage"`
}

var toolsDef = []any{
	map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "read_file",
			"description": "Read the contents of a local file by path.",
			"parameters": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path": map[string]any{"type": "string", "description": "File path to read"},
				},
				"required": []string{"path"},
			},
		},
	},
	map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "bash",
			"description": "Execute a shell command and return stdout/stderr.",
			"parameters": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string", "description": "Shell command to run"},
				},
				"required": []string{"command"},
			},
		},
	},
}

func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func dumpJSON(dir, name string, data []byte) {
	_ = os.MkdirAll(dir, 0o755)
	var buf bytes.Buffer
	if json.Indent(&buf, data, "", "  ") == nil {
		data = buf.Bytes()
	}
	_ = os.WriteFile(filepath.Join(dir, name), data, 0o644)
}

func callLLM(baseURL, apiKey string, req ChatReq, step int, traceDir string) (*ChatResp, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	dumpJSON(traceDir, fmt.Sprintf("req_%d.json", step), body)

	httpReq, err := http.NewRequest("POST", strings.TrimRight(baseURL, "/")+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+apiKey)

	resp, err := http.DefaultClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	dumpJSON(traceDir, fmt.Sprintf("resp_%d.json", step), raw)

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, string(raw))
	}
	var out ChatResp
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

func runTool(name, argsJSON string, autoYes bool, stdin *bufio.Reader) string {
	var args map[string]string
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return "error: invalid tool arguments json: " + err.Error()
	}
	switch name {
	case "read_file":
		b, err := os.ReadFile(args["path"])
		if err != nil {
			return "error: " + err.Error()
		}
		return string(b)
	case "bash":
		cmdStr := args["command"]
		if !autoYes {
			fmt.Printf("\n[确认执行 bash] %s (y/N): ", cmdStr)
			ans, _ := stdin.ReadString('\n')
			if strings.ToLower(strings.TrimSpace(ans)) != "y" {
				return "error: user rejected command execution"
			}
		}
		out, err := exec.Command("sh", "-c", cmdStr).CombinedOutput()
		if err != nil {
			return fmt.Sprintf("error: %v\noutput:\n%s", err, string(out))
		}
		return string(out)
	default:
		return "error: unknown tool " + name
	}
}

func runTurn(baseURL, apiKey, model string, messages *[]Message, globalStep *int, autoYes bool, stdin *bufio.Reader) {
	const maxSteps = 10
	for step := 1; step <= maxSteps; step++ {
		*globalStep++
		fmt.Printf("\n=== Step %d (trace #%d) ===\n", step, *globalStep)
		resp, err := callLLM(baseURL, apiKey, ChatReq{Model: model, Messages: *messages, Tools: toolsDef}, *globalStep, "trace")
		if err != nil {
			fmt.Fprintf(os.Stderr, "调用失败: %v\n", err)
			return
		}
		if len(resp.Choices) == 0 {
			fmt.Println("模型未返回结果")
			return
		}

		msg := resp.Choices[0].Message
		*messages = append(*messages, msg)

		if len(msg.ToolCalls) == 0 {
			fmt.Println("\n[Agent]")
			fmt.Println(msg.Content)
			fmt.Printf("\n(trace 已保存到 ./trace/ 目录, usage: %v)\n", resp.Usage)
			return
		}

		for _, tc := range msg.ToolCalls {
			fmt.Printf("-> 调用工具: %s(%s)\n", tc.Function.Name, tc.Function.Arguments)
			result := runTool(tc.Function.Name, tc.Function.Arguments, autoYes, stdin)
			*messages = append(*messages, Message{Role: "tool", ToolCallID: tc.ID, Content: result})
		}
	}
	fmt.Println("达到单轮最大步数限制，停止本轮")
}

func main() {
	autoYes := flag.Bool("y", false, "auto-approve bash commands")
	flag.Parse()

	apiKey := envOr("DEEPSEEK_API_KEY", os.Getenv("OPENAI_API_KEY"))
	baseURL := envOr("OPENAI_BASE_URL", "https://api.deepseek.com")
	model := envOr("OPENAI_MODEL", "deepseek-chat")
	if apiKey == "" {
		fmt.Println("请设置 DEEPSEEK_API_KEY 或 OPENAI_API_KEY")
		os.Exit(1)
	}

	messages := []Message{
		{Role: "system", Content: "You are a concise CLI assistant. Use tools when needed to inspect files or run commands."},
	}
	stdin := bufio.NewReader(os.Stdin)
	globalStep := 0

	if initPrompt := strings.Join(flag.Args(), " "); initPrompt != "" {
		messages = append(messages, Message{Role: "user", Content: initPrompt})
		runTurn(baseURL, apiKey, model, &messages, &globalStep, *autoYes, stdin)
	}

	fmt.Println("进入多轮对话模式（输入 exit 或 quit 退出）")
	for {
		fmt.Print("\nYou> ")
		line, err := stdin.ReadString('\n')
		prompt := strings.TrimSpace(line)
		if err != nil && prompt == "" {
			fmt.Println("\n再见！")
			return
		}
		if prompt == "" {
			continue
		}
		if prompt == "exit" || prompt == "quit" {
			fmt.Println("再见！")
			return
		}
		messages = append(messages, Message{Role: "user", Content: prompt})
		runTurn(baseURL, apiKey, model, &messages, &globalStep, *autoYes, stdin)
	}
}
