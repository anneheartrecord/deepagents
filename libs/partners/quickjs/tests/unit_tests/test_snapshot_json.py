"""Regression tests for JSON-safe QuickJS snapshot state."""

from __future__ import annotations

import json

from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from langchain_quickjs import CodeInterpreterMiddleware
from langchain_quickjs._snapshot import (
    coerce_record,
    decode_snapshot_payload,
    encode_snapshot_payload,
    replay_snapshot_chain,
)
from tests._common import FakeChatModel


def test_snapshot_state_materializes_as_json_safe_text() -> None:
    """Thread snapshots in graph state can be encoded by standard JSON tools."""
    agent = create_deep_agent(
        model=FakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "eval",
                                "args": {"code": "const answer = 42"},
                                "id": "call_1",
                                "type": "tool_call",
                            },
                        ],
                    ),
                    AIMessage(content="done"),
                ],
            ),
        ),
        middleware=[CodeInterpreterMiddleware()],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": "quickjs-json-safe-state"}}

    agent.invoke({"messages": [HumanMessage(content="set answer")]}, config)

    payload = agent.get_state(config).values["_quickjs_snapshot_payload"]
    assert isinstance(payload, str)
    assert decode_snapshot_payload(payload)
    json.dumps({"_quickjs_snapshot_payload": payload})


def test_replay_snapshot_chain_accepts_legacy_bytes_records() -> None:
    """Old checkpoints with bytes records are upgraded to JSON-safe state."""
    materialized = replay_snapshot_chain(b"", [("snap", b"legacy-snapshot")])

    assert isinstance(materialized, str)
    assert decode_snapshot_payload(materialized) == b"legacy-snapshot"


def test_empty_encoded_snapshot_record_remains_valid_anchor() -> None:
    """A valid empty anchor resets the materialized snapshot instead of skipping."""
    encoded_empty = encode_snapshot_payload(b"")

    assert coerce_record(("snap", encoded_empty)) == ("snap", b"")
    assert replay_snapshot_chain(b"previous", [("snap", encoded_empty)]) == ""
