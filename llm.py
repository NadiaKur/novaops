"""The only module that talks to a model provider.

Every model call in the project, chat or embedding, goes through a function in this file.
PROJECT-DESCRIPTION §6.6.

Two backends, chosen by config.MODEL_BACKEND (Milestone 9, decision M9-2):

  bedrock   boto3 straight to Bedrock with the AWS credentials of this process (local runs)
  gateway   the LiteLLM gateway's OpenAI-compatible API with a gateway key and an approved
            alias (config.GATEWAY_CHAT_ALIAS / GATEWAY_EMBED_ALIAS). The process holds NO
            AWS credentials; only the gateway container does (§16).

Callers do not change: converse() keeps taking and returning the Bedrock Converse shape
(text / toolUse / toolResult blocks), translated to and from the OpenAI shape here, and
chat_model() returns a LangChain chat model either way.
"""

import functools
import json
import math

import config


# -- bedrock -------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _client():
    import boto3
    return boto3.client("bedrock-runtime", region_name=config.AWS_REGION)


# -- gateway -------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _gateway():
    from openai import OpenAI
    if not config.LITELLM_API_KEY:
        raise RuntimeError("MODEL_BACKEND=gateway needs LITELLM_API_KEY (the gateway key)")
    # The gateway owns the model retries (its config's num_retries); one retry here covers
    # a dropped connection to the gateway itself.
    return OpenAI(base_url=f"{config.LITELLM_BASE_URL.rstrip('/')}/v1", api_key=config.LITELLM_API_KEY,
                  max_retries=1, timeout=120)


def _to_openai_messages(messages: list[dict], system: str | None) -> list[dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        texts = [b["text"] for b in m["content"] if "text" in b]
        if m["role"] == "assistant":
            calls = [{"id": b["toolUse"]["toolUseId"], "type": "function",
                      "function": {"name": b["toolUse"]["name"], "arguments": json.dumps(b["toolUse"]["input"])}}
                     for b in m["content"] if "toolUse" in b]
            msg = {"role": "assistant", "content": "".join(texts) or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        for b in m["content"]:
            if "toolResult" in b:
                r = b["toolResult"]
                out.append({"role": "tool", "tool_call_id": r["toolUseId"],
                            "content": "".join(c.get("text", json.dumps(c.get("json"))) for c in r["content"])})
        if texts:
            out.append({"role": "user", "content": "".join(texts)})
    return out


def _to_openai_tools(tool_config: dict) -> tuple[list[dict], object]:
    tools = [{"type": "function", "function": {"name": t["toolSpec"]["name"],
                                               "description": t["toolSpec"].get("description", ""),
                                               "parameters": t["toolSpec"]["inputSchema"]["json"]}}
             for t in tool_config.get("tools", [])]
    choice = tool_config.get("toolChoice") or {}
    if "tool" in choice:
        return tools, {"type": "function", "function": {"name": choice["tool"]["name"]}}
    return tools, "required" if "any" in choice else "auto"


def _from_openai(response) -> dict:
    msg = response.choices[0].message
    content = [{"text": msg.content}] if msg.content else []
    for call in msg.tool_calls or []:
        try:
            args = json.loads(call.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {}
        content.append({"toolUse": {"toolUseId": call.id, "name": call.function.name, "input": args}})
    usage = response.usage
    return {"output": {"message": {"role": "assistant", "content": content}},
            "stopReason": "tool_use" if msg.tool_calls else "end_turn",
            "usage": {"inputTokens": getattr(usage, "prompt_tokens", 0) or 0,
                      "outputTokens": getattr(usage, "completion_tokens", 0) or 0}}


# -- the three functions the project uses ----------------------------------------------------

def converse(
    messages: list[dict],
    system: str | None = None,
    tool_config: dict | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict:
    """One model call in the Bedrock Converse shape. Returns the Converse-shaped response.

    Used directly by the standalone workflows (Vendor, Renewal) and by scripts.
    The LangGraph agent uses chat_model() below, which wraps the same model.
    """
    if config.MODEL_BACKEND == "gateway":
        kwargs = {"model": config.GATEWAY_CHAT_ALIAS, "messages": _to_openai_messages(messages, system),
                  "max_tokens": max_tokens, "temperature": temperature}
        if tool_config:
            kwargs["tools"], kwargs["tool_choice"] = _to_openai_tools(tool_config)
        return _from_openai(_gateway().chat.completions.create(**kwargs))
    kwargs = {
        "modelId": config.MODEL_ID,
        "messages": messages,
        "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
    }
    if system:
        kwargs["system"] = [{"text": system}]
    if tool_config:
        kwargs["toolConfig"] = tool_config
    return _client().converse(**kwargs)


def text_of(response: dict) -> str:
    """The concatenated text blocks of a Converse response."""
    return "".join(
        block["text"] for block in response["output"]["message"]["content"] if "text" in block
    )


def chat_model(temperature: float = 0.0, max_tokens: int = 1024):
    """The same model as a LangChain chat model, for the LangGraph agent."""
    if config.MODEL_BACKEND == "gateway":
        from langchain_openai import ChatOpenAI

        class GatewayChat(ChatOpenAI):
            # Structured output as a forced tool call, the way the Bedrock model does it;
            # the OpenAI default (response_format json_schema) is not what Bedrock serves.
            def with_structured_output(self, schema, *, method="function_calling", **kwargs):
                return super().with_structured_output(schema, method=method, **kwargs)

        return GatewayChat(model=config.GATEWAY_CHAT_ALIAS, base_url=f"{config.LITELLM_BASE_URL.rstrip('/')}/v1",
                           api_key=config.LITELLM_API_KEY or "missing", temperature=temperature,
                           max_tokens=max_tokens, max_retries=1, timeout=120)
    from langchain_aws import ChatBedrockConverse  # imported lazily: the server does not need it

    return ChatBedrockConverse(
        model=config.MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def embed(text: str) -> list[float]:
    """One Titan V2 embedding, normalized so inner product equals cosine similarity."""
    if config.MODEL_BACKEND == "gateway":
        vec = _gateway().embeddings.create(model=config.GATEWAY_EMBED_ALIAS, input=[text],
                                           dimensions=config.EMBED_DIM).data[0].embedding
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
    response = _client().invoke_model(
        modelId=config.EMBED_MODEL_ID,
        body=json.dumps({"inputText": text, "dimensions": config.EMBED_DIM, "normalize": True}),
    )
    return json.loads(response["body"].read())["embedding"]
