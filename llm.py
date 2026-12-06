"""The only module that talks to a model provider.

Every Bedrock call in the project, chat or embedding, goes through a function in
this file. Swapping the provider (or routing through a LiteLLM gateway) touches
this file and nothing else. PROJECT-DESCRIPTION §6.6.
"""

import functools
import json

import boto3

import config


@functools.lru_cache(maxsize=1)
def _client():
    return boto3.client("bedrock-runtime", region_name=config.AWS_REGION)


def converse(
    messages: list[dict],
    system: str | None = None,
    tool_config: dict | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
) -> dict:
    """One Bedrock Converse call. Returns the raw response.

    Used directly by the standalone workflows (Vendor, Renewal) and by scripts.
    The LangGraph agent uses chat_model() below, which wraps the same model.
    """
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
    from langchain_aws import ChatBedrockConverse  # imported lazily: the server does not need it

    return ChatBedrockConverse(
        model=config.MODEL_ID,
        region_name=config.AWS_REGION,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def embed(text: str) -> list[float]:
    """One Titan V2 embedding, normalized so inner product equals cosine similarity."""
    response = _client().invoke_model(
        modelId=config.EMBED_MODEL_ID,
        body=json.dumps({"inputText": text, "dimensions": config.EMBED_DIM, "normalize": True}),
    )
    return json.loads(response["body"].read())["embedding"]
