"""The two replaceable ports of §11 "Integration boundary", and their mocks.

  NotificationAdapter    internal decision requests and user notifications out; internal
                         events (approval, Finance clearance, security review) in
  ProviderEmailAdapter   the vendor email out; the vendor's reply in

The mocks are the required implementation: every outgoing message is written to the
persistent outbox (renewal_outbox), inbound items come from the supplied fixtures. A delivery
the mock is told it cannot confirm is recorded `uncertain`, never `sent` (NFR-05, AC-09).
Real Slack / email adapters would implement the same two methods; tests inject the mocks.
"""

import json
import random
from typing import Protocol

import config
from renewal import store

EVENTS_PATH = config.RENEWAL_DIR / "internal_approval_events.jsonl"
MANIFEST_PATH = config.RENEWAL_DIR / "provider_reply_manifest.json"


class NotificationAdapter(Protocol):
    def send(self, conn, *, dedupe_key: str, run_id: str | None, channel: str, kind: str,
             recipient_id: str | None, recipient: str, subject: str, body: str, at: str) -> bool: ...

    def event(self, event_id: str) -> dict: ...


class ProviderEmailAdapter(Protocol):
    def send(self, conn, *, dedupe_key: str, run_id: str, recipient: str, subject: str, body: str,
             message_id: str, at: str) -> bool: ...

    def fetch_reply(self, fixture_id: str | None = None, seed: int | None = None) -> tuple[str, str]: ...


class MockNotifications:
    """Writes to the outbox; reads internal events from internal_approval_events.jsonl."""

    def __init__(self, confirm_delivery: bool = True):
        self.confirm_delivery = confirm_delivery

    def send(self, conn, *, dedupe_key, run_id, channel, kind, recipient_id, recipient, subject, body, at) -> bool:
        return store.outbox_add(conn, dedupe_key=dedupe_key, run_id=run_id, port="notification",
                                channel=channel, kind=kind, recipient_id=recipient_id, recipient=recipient,
                                subject=subject, body=body,
                                status="sent" if self.confirm_delivery else "uncertain",
                                message_id=None, at=at)

    @staticmethod
    def events() -> list[dict]:
        return [json.loads(line) for line in EVENTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    def event(self, event_id: str) -> dict:
        for e in self.events():
            if e["event_id"] == event_id:
                return e
        raise KeyError(f"no internal event {event_id} in {EVENTS_PATH.name}")


class MockProvider:
    """Writes the vendor email to the outbox; returns one supplied .eml reply, chosen by
    fixture id, or by seed with the manifest's demo weights (deterministic for a seed)."""

    def __init__(self, confirm_delivery: bool = True):
        self.confirm_delivery = confirm_delivery

    def send(self, conn, *, dedupe_key, run_id, recipient, subject, body, message_id, at) -> bool:
        return store.outbox_add(conn, dedupe_key=dedupe_key, run_id=run_id, port="provider_email",
                                channel="email", kind="provider_request", recipient_id=None,
                                recipient=recipient, subject=subject, body=body,
                                status="sent" if self.confirm_delivery else "uncertain",
                                message_id=message_id, at=at)

    @staticmethod
    def manifest() -> list[dict]:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    def fetch_reply(self, fixture_id=None, seed=None) -> tuple[str, str]:
        entries = self.manifest()
        if fixture_id:
            match = [e for e in entries if e["fixture_id"] == fixture_id]
            if not match:
                raise KeyError(f"no provider reply fixture {fixture_id}")
            entry = match[0]
        else:
            rng = random.Random(seed)
            entry = rng.choices(entries, weights=[e["demo_weight"] for e in entries])[0]
        return entry["fixture_id"], (config.RENEWAL_DIR / entry["path"]).read_text(encoding="utf-8")
