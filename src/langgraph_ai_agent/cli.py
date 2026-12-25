"""CLI smoke entrypoint with HITL support."""

from __future__ import annotations

import argparse
import sys
import traceback

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from langgraph_ai_agent.bootstrap import build_app
from langgraph_ai_agent.logging_config import configure_logging, get_logger
from langgraph_ai_agent.text import extract_text

logger = get_logger(__name__)


def _format_user_error(exc: BaseException) -> str:
    """Short, actionable error text for CLI / UI surfaces."""
    name = type(exc).__name__
    msg = str(exc).strip() or "(no details)"
    # Collapse multi-line API errors to the first meaningful line.
    first = next((line.strip() for line in msg.splitlines() if line.strip()), msg)
    if len(first) > 400:
        first = first[:397] + "..."
    return f"{name}: {first}"


def _print_bot_reply(result: dict | object) -> None:
    messages = result.get("messages", []) if isinstance(result, dict) else []
    if messages:
        last = messages[-1]
        print(f"Bot: {extract_text(getattr(last, 'content', last))}\n")
    else:
        print("Bot: (no response)\n")


def _run_turn(app, user_input: str, config: dict, *, interactive: bool) -> int:
    try:
        result = app.agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
    except Exception as exc:  # noqa: BLE001 — surface failures to the operator
        logger.exception("Agent invoke failed")
        print(f"Error: {_format_user_error(exc)}", file=sys.stderr)
        return 1

    interrupts = result.get("__interrupt__", []) if isinstance(result, dict) else []
    if not interrupts:
        snapshot = app.agent.get_state(config)
        interrupts = getattr(snapshot, "interrupts", None) or ()

    if interrupts:
        first = interrupts[0]
        prompt = getattr(first, "value", first)
        print(f"HITL: {prompt}")
        if not interactive:
            print("Error: HITL interrupt requires interactive mode.", file=sys.stderr)
            return 2
        decision = input("Your decision (yes/no): ").strip().lower() or "no"
        try:
            result = app.agent.invoke(Command(resume=decision), config=config)
        except Exception as exc:  # noqa: BLE001
            logger.exception("HITL resume failed")
            print(f"Error: {_format_user_error(exc)}", file=sys.stderr)
            return 1

    _print_bot_reply(result)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="langgraph-ai-agent",
        description="Interactive smoke CLI for the LangGraph agent (HITL aware).",
    )
    parser.add_argument(
        "--thread",
        default="cli-demo",
        help="Thread id for checkpointing (default: cli-demo)",
    )
    parser.add_argument(
        "--message",
        "-m",
        help="Send a single message and exit (non-interactive smoke).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Build the app and verify the chat model responds, then exit.",
    )
    args = parser.parse_args(argv)

    configure_logging()
    config = {"configurable": {"thread_id": args.thread}}

    try:
        app = build_app()
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to build app")
        print(f"Error: failed to start agent — {_format_user_error(exc)}", file=sys.stderr)
        return 1

    if args.check:
        from langgraph_ai_agent.providers.chat.factory import ChatModelFactory

        print(
            f"ok build llm={app.settings.llm_provider}/{app.settings.llm_model} "
            f"checkpointer={app.settings.checkpointer_backend}"
        )
        try:
            llm = ChatModelFactory.create(app.settings)
            reply = llm.invoke("Reply with exactly: OK")
            text = extract_text(getattr(reply, "content", reply))
            print(f"ok chat_check: {text}")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Chat model check failed")
            print(f"Error: {_format_user_error(exc)}", file=sys.stderr)
            return 1
        return 0

    if args.message is not None:
        message = args.message.strip()
        if not message:
            print("Error: --message must be non-empty", file=sys.stderr)
            return 2
        return _run_turn(app, message, config, interactive=False)

    print("Agentic Chatbot CLI (type 'exit' or 'quit' to stop)\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return 0

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            return 0
        if not user_input:
            continue

        code = _run_turn(app, user_input, config, interactive=True)
        if code != 0:
            # Keep the REPL alive; errors are already printed.
            continue

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:  # noqa: BLE001 — last-resort crash report
        traceback.print_exc()
        raise
