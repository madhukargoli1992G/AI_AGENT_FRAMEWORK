import json
import math
import os
from datetime import datetime
from typing import Any, Dict

from openai import OpenAI
from rich import print


# ---------- Local "tools" your agent can call ----------
def tool_calculator(expression: str) -> str:
    """Safely evaluate simple math expressions."""
    allowed = {"__builtins__": {}}
    safe_names = {"math": math}
    try:
        result = eval(expression, allowed, safe_names)
        return str(result)
    except Exception as e:
        return f"Calculator error: {e}"


def tool_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def tool_read_text_file(path: str) -> str:
    if not os.path.exists(path):
        return f"File not found: {path}"
    if os.path.isdir(path):
        return f"Path is a directory, not a file: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return f"Read error: {e}"


TOOLS = {
    "calculator": tool_calculator,
    "now": lambda _: tool_now(),
    "read_text_file": tool_read_text_file,
}

TOOL_SCHEMA = """
You may call tools using EXACTLY this format on a single line:
TOOL_CALL: {"name": "<tool_name>", "args": {...}}

Available tools:
1) calculator: args = {"expression": "2+2*10"}
2) now: args = {}
3) read_text_file: args = {"path": "README.md"}

If you use a tool, wait for TOOL_RESULT and then continue.
If no tool is needed, answer normally.
"""


# ---------- Ollama (OpenAI-compatible) client ----------
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"  # dummy value
)


def run_agent(user_input: str, model: str = "llama3.2:3b", max_steps: int = 6) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful tool-using assistant.\n\n" + TOOL_SCHEMA},
        {"role": "user", "content": user_input},
    ]

    for step in range(max_steps):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
        )
        text = resp.choices[0].message.content or ""
        print(f"\n[bold cyan]MODEL[/bold cyan] step {step+1}:\n{text}")

        # Check for tool call
        if "TOOL_CALL:" in text:
            # Extract JSON after TOOL_CALL:
            try:
                tool_line = [line for line in text.splitlines() if line.strip().startswith("TOOL_CALL:")][0]
                payload = tool_line.split("TOOL_CALL:", 1)[1].strip()
                call = json.loads(payload)
                name = call.get("name")
                args = call.get("args", {})

                if name not in TOOLS:
                    tool_result = f"Unknown tool: {name}"
                else:
                    # Run tool
                    if name == "calculator":
                        tool_result = TOOLS[name](args.get("expression", ""))
                    elif name == "read_text_file":
                        tool_result = TOOLS[name](args.get("path", ""))
                    elif name == "now":
                        tool_result = tool_now()
                    else:
                        tool_result = f"Tool wired but not handled: {name}"

                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": f"TOOL_RESULT: {tool_result}"})
                print(f"\n[bold green]TOOL_RESULT[/bold green]:\n{tool_result}")
                continue

            except Exception as e:
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": f"TOOL_RESULT: Tool call parse error: {e}"})
                continue

        # No tool call → final answer
        return text.strip()

    return "Stopped: reached max steps without finishing."


if __name__ == "__main__":
    print("[bold]Local Agent (Ollama) — type 'exit' to quit[/bold]")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        answer = run_agent(q)
        print(f"\n[bold magenta]FINAL[/bold magenta]:\n{answer}\n")
