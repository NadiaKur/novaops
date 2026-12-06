"""The renewal worker: the event plane, a separate entry point and container from the API (§16).

    python -m renewal.worker            run forever: drain the inbox every few seconds
    python -m renewal.worker --once     drain what is queued, then exit
    python -m renewal.worker --check    container health check: the heartbeat is fresh

Each item runs through RenewalWorkflow exactly as the CLI does (a new workflow object per
item, so every item is also a restart from the checkpointer). A failing item is recorded as
`failed` with its error and the worker carries on; it never takes the API down with it.
"""

import argparse
import sys
import time
import traceback
from datetime import date

import config
from renewal import inbox
from renewal.workflow import RenewalWorkflow


def run_item(item: dict):
    p = item["payload"]
    with RenewalWorkflow() as wf:
        if item["kind"] == "schedule":
            return wf.schedule(date.fromisoformat(p["as_of"]))
        if item["kind"] == "event":
            return wf.event(p["event_id"])
        if item["kind"] == "reply":
            return wf.reply(fixture_id=p["fixture_id"])
    raise ValueError(f"unknown inbox kind {item['kind']}")


def drain() -> int:
    done = 0
    while (item := inbox.claim()) is not None:
        try:
            inbox.finish(item["inbox_id"], True, run_item(item))
        except Exception as exc:                          # recorded, not fatal
            inbox.finish(item["inbox_id"], False, {"error": f"{type(exc).__name__}: {exc}",
                                                   "trace": traceback.format_exc()[-2000:]})
        done += 1
    return done


def beat() -> None:
    config.WORKER_HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
    config.WORKER_HEARTBEAT.write_text(str(time.time()), encoding="utf-8")


def healthy() -> bool:
    try:
        age = time.time() - float(config.WORKER_HEARTBEAT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return age < max(30.0, 5 * config.WORKER_POLL_SECONDS)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--once", action="store_true")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        return 0 if healthy() else 1
    recovered = inbox.recover()
    print(f"renewal worker up (poll {config.WORKER_POLL_SECONDS}s, recovered {recovered} item(s))", flush=True)
    while True:
        beat()
        n = drain()
        if n:
            print(f"processed {n} inbox item(s)", flush=True)
        if args.once:
            return 0
        time.sleep(config.WORKER_POLL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
