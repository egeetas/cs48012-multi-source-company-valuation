"""Chat Completions settings shared by valuation and ReAct."""

DEFAULT_OPENAI_MODEL = "gpt-6-luna"


def openai_chat_options(model: str) -> dict:
    if model == "gpt-6-luna":
        # Luna supports function calls in Chat Completions with reasoning disabled.
        return {"reasoning_effort": "none"}
    return {"temperature": 0}
