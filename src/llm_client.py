"""
OpenAI Model Adapter
====================
One place that knows which OpenAI API a model needs.

  - OPENAI_MODEL selects the model (default gpt-4o-mini).
  - gpt-4 family models use Chat Completions with temperature 0, as before.
  - Newer reasoning models (for example gpt-6.2-sol) only allow function tools on
    the Responses API and reject temperature 0. chat_step translates the
    Chat Completions-style message list the ReAct loops keep into Responses input
    and returns the reply in the same shape, so the loops stay unchanged.
  - OPENAI_REASONING_EFFORT sets the reasoning effort for those models (default medium).
"""

from __future__ import annotations

import os
from types import SimpleNamespace

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_REASONING_EFFORT = "medium"


def configured_model() -> str:
    return os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL


def reasoning_effort() -> str:
    return os.environ.get("OPENAI_REASONING_EFFORT", "").strip() or DEFAULT_REASONING_EFFORT


def uses_chat_completions(model: str) -> bool:
    """gpt-4 family models keep the Chat Completions path with temperature 0."""
    return model.startswith("gpt-4")


def chat_model(model: str):
    """LangChain chat model for single prompts (assumptions, report, LLM-assisted plan)."""
    from langchain_openai import ChatOpenAI
    if uses_chat_completions(model):
        return ChatOpenAI(model=model, temperature=0, cache=False)
    return ChatOpenAI(model=model, reasoning_effort=reasoning_effort(), cache=False)


def _tool_call(call_id: str, name: str, arguments: str):
    """Mirror the attribute shape of an OpenAI Chat Completions tool call."""
    return SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def _responses_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "name": t["function"]["name"], "description": t["function"].get("description", ""),
             "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}), "strict": False}
            for t in tools]


def _responses_tool_choice(tool_choice):
    if isinstance(tool_choice, dict):
        return {"type": "function", "name": tool_choice["function"]["name"]}
    return tool_choice


def to_responses_input(messages: list[dict]) -> list[dict]:
    """Translate Chat Completions messages into Responses input items."""
    items: list[dict] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            items.append({"type": "function_call_output", "call_id": message["tool_call_id"],
                          "output": message["content"]})
        elif role == "assistant" and message.get("_response_items"):
            items.extend(message["_response_items"])  # keeps reasoning items for the next turn
        elif role == "assistant":
            if message.get("content"):
                items.append({"role": "assistant", "content": message["content"]})
            for call in message.get("tool_calls") or []:
                items.append({"type": "function_call", "call_id": call["id"],
                              "name": call["function"]["name"], "arguments": call["function"]["arguments"]})
        else:
            items.append({"role": role, "content": message["content"]})
    return items


def chat_step(client, model: str, messages: list[dict], tools: list[dict], *, tool_choice,
              parallel_tool_calls: bool = False, json_output: bool = False):
    """One model turn. Returns an object with .content, .tool_calls, .response_items and .usage."""
    if uses_chat_completions(model):
        kwargs = {"response_format": {"type": "json_object"}} if json_output else {}
        response = client.chat.completions.create(
            model=model, messages=[{k: v for k, v in m.items() if k != "_response_items"} for m in messages],
            tools=tools, tool_choice=tool_choice, parallel_tool_calls=parallel_tool_calls, temperature=0, **kwargs,
        )
        message = response.choices[0].message
        usage = getattr(response, "usage", None)
        return SimpleNamespace(content=message.content or "", tool_calls=list(message.tool_calls or []),
                               response_items=[], usage={"input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                                                         "output_tokens": getattr(usage, "completion_tokens", 0) or 0})

    kwargs = {"text": {"format": {"type": "json_object"}}} if json_output else {}
    response = client.responses.create(
        model=model, input=to_responses_input(messages), tools=_responses_tools(tools),
        tool_choice=_responses_tool_choice(tool_choice), parallel_tool_calls=parallel_tool_calls,
        reasoning={"effort": reasoning_effort()}, store=False, include=["reasoning.encrypted_content"], **kwargs,
    )
    calls = [_tool_call(item.call_id, item.name, item.arguments)
             for item in response.output if item.type == "function_call"]
    usage = getattr(response, "usage", None)
    return SimpleNamespace(content=response.output_text or "", tool_calls=calls,
                           response_items=[item.model_dump(exclude_none=True) for item in response.output],
                           usage={"input_tokens": getattr(usage, "input_tokens", 0) or 0,
                                  "output_tokens": getattr(usage, "output_tokens", 0) or 0})
