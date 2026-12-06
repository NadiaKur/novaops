"""Talk to the agent in a terminal, as any NovaOps employee.

Optional and ungraded (§6.6). It calls the same AgentRuntime.run_turn the tests and
the eval harness call: caller and thread go in, nothing else is different.

    python -m scripts.chat                 # as E010 Rachel Stein (UG_REGULAR)
    python -m scripts.chat E001 UG_REGULAR # as Maya Cohen
    python -m scripts.chat E004 UG_HR      # as Sara Ben-David (HR)

Commands:  /new  start a new thread      /quit  exit
"""

import asyncio
import sys

from agent.runtime import AgentRuntime, ToolServerDown, new_thread_id


async def main(caller_id: str, user_group: str) -> None:
    thread = new_thread_id()
    print(f"NovaOps assistant. You are {caller_id} ({user_group}). Thread {thread}.")
    print("Type /new for a new conversation, /quit to exit.\n")
    async with AgentRuntime() as rt:
        while True:
            try:
                message = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not message:
                continue
            if message == "/quit":
                break
            if message == "/new":
                thread = new_thread_id()
                print(f"(new thread {thread})\n")
                continue
            r = await rt.run_turn(message, caller_id=caller_id, user_group=user_group,
                                  thread_id=thread, tags=["chat"])
            print(f"\nassistant> {r.answer or r.error}\n")
            print(f"  [{r.status} | {r.intent} -> {r.scope} | tools: {', '.join(r.tools_used) or 'none'}"
                  f" | {r.latency_ms} ms]")
            print(f"  [trace: {r.trace_url}]\n")


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        asyncio.run(main(args[0] if args else "E010", args[1] if len(args) > 1 else "UG_REGULAR"))
    except ToolServerDown as exc:
        print(f"\n{exc}\n")
        sys.exit(1)
