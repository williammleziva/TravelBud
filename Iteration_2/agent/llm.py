"""Thin wrapper around the model API. Swap the body of call_model if you'd
rather use OpenAI; keep the same return shape (an object with .content and
.usage) so governance.py and loop.py don't need to change.
"""
import json
import os
import anthropic

from types import SimpleNamespace
from huggingface_hub import InferenceClient


def max_output_tokens():
    raw = os.environ.get("MAX_OUTPUT_TOKENS", "4096")
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError("MAX_OUTPUT_TOKENS must be a positive integer") from exc
    if limit <= 0:
        raise ValueError("MAX_OUTPUT_TOKENS must be a positive integer")
    return limit

def match_anthropic_format(hf_response):
    """Map an HF chat-completions response to Anthropic's .content / .usage shape."""
    message = hf_response.choices[0].message
    content = []
    if message.content:
        content.append(SimpleNamespace(type="text", text=message.content))

    tool_calls = getattr(message, "tool_calls", None) or []

    for tc in tool_calls:
        content.append(SimpleNamespace(
            type="tool_use",
            id=tc.id,
            name=tc.function.name,
            input=json.loads(tc.function.arguments),
        ))

    usage = getattr(hf_response, "usage", None)
    return SimpleNamespace(
        content=content,
        stop_reason=getattr(hf_response.choices[0], "finish_reason", None),
        usage=SimpleNamespace(
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
            output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
        ),
    )

def _messages_for_hf(messages):
    """Translate Anthropic-style tool turns to chat-completions messages."""
    result = []
    for message in messages:
        content = message["content"]
        if message["role"] == "assistant" and isinstance(content, list):
            text = "\n".join(block.text for block in content if block.type == "text")
            tool_calls = [
                {
                    "id": block.id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": json.dumps(block.input)},
                }
                for block in content if block.type == "tool_use"
            ]
            assistant = {"role": "assistant", "content": text or None}
            if tool_calls:
                assistant["tool_calls"] = tool_calls
            result.append(assistant)
        elif message["role"] == "user" and isinstance(content, list):
            for block in content:
                result.append({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": block["content"],
                })
        else:
            result.append(message)
    return result


def _tools_for_hf(tools):
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in tools
    ]


def call_model_hf(messages, tools, system_prompt):
    client = InferenceClient(api_key=os.environ["HUGGINGFACEHUB_API_TOKEN"])
    serialized_messages = _messages_for_hf(messages)
    hf_tools = _tools_for_hf(tools)
    hf_response = client.chat.completions.create(
        model=os.environ.get("HF_MODEL"),
        max_tokens=max_output_tokens(),
        messages=[{"role": "system", "content": system_prompt}, *serialized_messages],
        **({"tools": hf_tools} if hf_tools else {}),
    )
    return match_anthropic_format(hf_response)


def call_model_anthropic(messages, tools, system_prompt):
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    return client.messages.create(
        model=os.environ.get("FINAL_PROJECT_MODEL"),
        max_tokens=max_output_tokens(),
        system=system_prompt,
        messages=messages,
        **({"tools": tools} if tools else {}),
    )


def call_model(messages, tools, system_prompt):
    if os.environ.get("MODEL_MODE") == "cheap":
        return call_model_hf(messages, tools, system_prompt)
    return call_model_anthropic(messages, tools, system_prompt)
