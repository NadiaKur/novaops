"""llm.py's gateway backend, offline: the Converse <-> OpenAI translation the standalone
workflows rely on (forced tool, retry with a toolResult), with a fake gateway client."""

from types import SimpleNamespace as NS

import config
import llm

TOOL_CONFIG = {"tools": [{"toolSpec": {"name": "submit", "description": "d",
                                       "inputSchema": {"json": {"type": "object", "properties": {}}}}}],
               "toolChoice": {"tool": {"name": "submit"}}}


def test_messages_and_tools_translate():
    msgs = [{"role": "user", "content": [{"text": "doc"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "t1", "name": "submit", "input": {"a": 1}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "t1", "status": "error",
                                                         "content": [{"text": "fix it"}]}}]}]
    out = llm._to_openai_messages(msgs, "sys")
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool"]
    assert out[2]["tool_calls"][0]["function"] == {"name": "submit", "arguments": '{"a": 1}'}
    assert out[3] == {"role": "tool", "tool_call_id": "t1", "content": "fix it"}
    tools, choice = llm._to_openai_tools(TOOL_CONFIG)
    assert tools[0]["function"]["name"] == "submit"
    assert choice == {"type": "function", "function": {"name": "submit"}}
    assert llm._to_openai_tools({"tools": [], "toolChoice": {"any": {}}})[1] == "required"


def test_converse_through_gateway_returns_converse_shape(monkeypatch):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        call = NS(id="c1", function=NS(name="submit", arguments='{"vendor_name": "X"}'))
        return NS(choices=[NS(message=NS(content=None, tool_calls=[call]))],
                  usage=NS(prompt_tokens=10, completion_tokens=3))

    monkeypatch.setattr(config, "MODEL_BACKEND", "gateway")
    monkeypatch.setattr(llm, "_gateway", lambda: NS(chat=NS(completions=NS(create=create))))
    r = llm.converse([{"role": "user", "content": [{"text": "hi"}]}], system="s", tool_config=TOOL_CONFIG)
    assert seen["model"] == config.GATEWAY_CHAT_ALIAS and seen["tool_choice"]["function"]["name"] == "submit"
    assert r["output"]["message"]["content"] == [{"toolUse": {"toolUseId": "c1", "name": "submit",
                                                              "input": {"vendor_name": "X"}}}]
    assert r["usage"] == {"inputTokens": 10, "outputTokens": 3}


def test_embedding_through_gateway_is_normalized(monkeypatch):
    monkeypatch.setattr(config, "MODEL_BACKEND", "gateway")
    monkeypatch.setattr(llm, "_gateway", lambda: NS(embeddings=NS(
        create=lambda **kw: NS(data=[NS(embedding=[3.0, 4.0])]))))
    assert llm.embed("x") == [0.6, 0.8]
