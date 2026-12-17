"""Runtime sidecar for one CRM-Agent-Bench Harbor trial.

Hosts the upstream stateful tool world and the upstream LLM user simulator for
a single task, and serves the agent's `crm` client over a unix socket. It
mirrors the conversation loop of upstream `harness.bench_runner.run_task`:

*   the simulated user opens the conversation and replies after every
    assistant turn, until it stops or the turn cap is reached;
*   tool calls run through the upstream `ToolRegistry` and are recorded with
    the execution status the upstream grader reads.

The hidden user goal, the backend state, and the trace live only in this
container. The trace is rewritten after every operation so that Harbor can
collect it as a sidecar artifact when the agent phase ends.

Runs inside the `crm-agent-bench-base` image, which provides the pinned
upstream checkout on PYTHONPATH.
"""

import argparse
import asyncio
from collections.abc import Mapping
import dataclasses
import json
import os
import pathlib
import random
import tempfile
import time
from typing import Any

from harness import benchmark_spec
from harness import user_simulator
from harness.llm import create_llm_client
from harness.llm import usage_tracker
from harness.tools import environment as tool_environment

# Importing the package registers every domain's tool world.
import harness.tools.domains  # pylint: disable=unused-import

DEFAULT_SOCKET = "/crm/ipc/crm.sock"
DEFAULT_TRACE = "/crm/out/trace.json"
TRACE_SCHEMA_VERSION = 1
_EMPTY_RESPONSE = "[EMPTY_RESPONSE]"
# How long `start` and `say` wait for the simulated user before answering
# "still replying". Agents run shell commands under a timeout (often 30 s); a
# command killed while waiting would lose the reply. The reply is still
# produced in the background and `crm status` returns it once ready.
_REPLY_WAIT_SEC = float(os.environ.get("CRM_REPLY_WAIT_SEC", "20"))
_MAX_REQUEST_BYTES = 16 * 1024 * 1024

# Upstream excludes these from its success-rate denominator; the grader maps
# them to a trial error instead of a reward.
_KIND_SIM_TIMEOUT = "user_simulator_timeout"
_KIND_SIM_DIVERGENCE = "user_simulator_divergence"
_KIND_SIM_ERROR = "user_simulator_error"
# Upstream grades this one as a task failure.
_KIND_HALLUCINATED_TOOL = "hallucinated_tool"


def load_task(task_id: str) -> tuple[str, dict[str, Any], dict[str, Any]]:
  """Returns the (domain, task, manifest) of `task_id` in the frozen set."""
  manifest = benchmark_spec.load_manifest()
  for domain, task in benchmark_spec.iter_frozen_tasks(manifest):
    if task["id"] == task_id:
      return domain, task, manifest
  raise KeyError(f"task {task_id!r} is not in the frozen benchmark")


class Runtime:
  """State of one trial: tool world, simulated user, and the trace."""

  def __init__(
      self,
      domain: str,
      task: Mapping[str, Any],
      manifest: Mapping[str, Any],
      trace_path: pathlib.Path,
  ):
    self._task = task
    self._domain = domain
    self._manifest = manifest
    self._trace_path = trace_path
    self._defaults = benchmark_spec.executor_environment(
        benchmark_spec.executor_config(dict(manifest))
    )
    self._max_turns = int(self._setting("MAX_TURNS"))
    self._user_step_timeout = int(self._setting("USER_STEP_TIMEOUT"))
    self._user_model = self._setting("USER_LLM_MODEL")
    # Upstream seeds `random` once per trial, before the tool world exists;
    # the tool worlds use it only to mint record identifiers.
    self._seed = benchmark_spec.derive_trial_seed(
        int(self._setting("BASE_SEED")), task["id"], 0
    )
    random.seed(self._seed)
    self._env = tool_environment.create_environment(
        domain, initial_state=task.get("initial_state")
    )
    self._registry = self._env.create_registry()
    self._lock = asyncio.Lock()
    self._user_sim = None
    self._user_llm = None
    self._started = False
    self._over = False
    self._stopped = False
    self._opening: dict[str, Any] | None = None
    self._in_flight: asyncio.Task[dict[str, Any]] | None = None
    self._last_reply: dict[str, Any] | None = None
    self._error: str | None = None
    self._error_kind: str | None = None
    self._turns: list[dict[str, Any]] = []
    self._tool_calls: list[dict[str, Any]] = []
    self._pending_calls: list[dict[str, Any]] = []
    self._assistant_turns = 0
    self._user_sim_seconds = 0.0
    self.write_trace()

  def _setting(self, name: str) -> str:
    return benchmark_spec.executor_value(name, self._defaults)

  # ── Trace ────────────────────────────────────────────────────────────────

  def trace(self) -> dict[str, Any]:
    """Returns the trace the verifier grades."""
    usage = {}
    if self._user_llm is not None:
      usage = dataclasses.asdict(self._user_llm.snapshot())
    return {
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "task_id": self._task["id"],
        "domain": self._domain,
        "benchmark_version": str(self._manifest["benchmark_version"]),
        "dataset_version": str(self._manifest["dataset_version"]),
        "upstream_commit": os.environ.get("CRM_UPSTREAM_COMMIT", ""),
        "seed": self._seed,
        "max_turns": self._max_turns,
        "started": self._started,
        "stopped": self._stopped,
        "conversation_over": self._over,
        "num_turns": sum(1 for turn in self._turns if turn["role"] == "user"),
        "assistant_turns": self._assistant_turns,
        "turns": self._turns,
        "tools_called": [call["name"] for call in self._tool_calls],
        "tool_calls_detail": self._tool_calls,
        "unanswered_tool_calls": len(self._pending_calls),
        "error": self._error,
        "error_kind": self._error_kind,
        "final_state": self._env.get_state(),
        "user_sim_model": self._user_model,
        "user_sim_strategy": self._setting("USER_STRATEGY"),
        "user_sim_usage": usage,
        "user_sim_seconds": self._user_sim_seconds,
        "written_at": time.time(),
    }

  def write_trace(self) -> None:
    """Atomically rewrites the trace file."""
    self._trace_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=".trace.", dir=self._trace_path.parent
    )
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
      json.dump(self.trace(), stream, ensure_ascii=False, default=str)
    os.replace(temp_name, self._trace_path)

  def status(self) -> dict[str, Any]:
    """Returns the conversation status; safe to show the agent."""
    status = {
        "ok": True,
        "started": self._started,
        "conversation_over": self._over,
        "customer_is_replying": self._replying(),
        "last_customer_message": None,
        "assistant_turns_used": self._assistant_turns,
        "assistant_turns_allowed": self._max_turns,
    }
    if self._last_reply is not None and not self._replying():
      status["last_customer_message"] = self._last_reply.get("customer_message")
      if self._last_reply.get("note"):
        status["note"] = self._last_reply["note"]
    return status

  def _replying(self) -> bool:
    return self._in_flight is not None and not self._in_flight.done()

  # ── Simulated user ───────────────────────────────────────────────────────

  def _make_user_sim(self):
    """Builds the upstream user simulator with the upstream settings."""
    self._user_llm = usage_tracker.UsageTrackingClient(
        create_llm_client(
            provider=self._setting("USER_LLM_PROVIDER"),
            model=self._user_model,
            api_key=os.environ.get("USER_LLM_API_KEY") or None,
            base_url=os.environ.get("USER_LLM_BASE_URL") or None,
            reasoning_effort=self._setting("USER_LLM_REASONING_EFFORT") or None,
        )
    )
    return user_simulator.load_user_simulator(
        strategy=self._setting("USER_STRATEGY"),
        llm=self._user_llm,
        max_tokens=int(self._setting("USER_MAX_TOKENS")),
        temperature=float(self._setting("USER_TEMPERATURE")),
        max_message_chars=int(self._setting("USER_MAX_MESSAGE_CHARS")),
    )

  def _fail(self, error: str, kind: str) -> None:
    self._error = error
    self._error_kind = kind
    self._over = True

  async def _user_step(self, agent_message: str, where: str) -> str | None:
    """Returns the simulated user's next message, or None after a failure."""
    started = time.monotonic()
    try:
      if self._user_sim is None:
        self._user_sim = self._make_user_sim()
        self._user_sim.reset(self._task["instruction"])
      message = await asyncio.wait_for(
          self._user_sim.step(agent_message), timeout=self._user_step_timeout
      )
    except TimeoutError:
      self._fail(
          f"UserSimulatorTimeout: {where} exceeded {self._user_step_timeout}s",
          _KIND_SIM_TIMEOUT,
      )
      return None
    except user_simulator.UserSimulatorError as e:
      self._fail(f"{type(e).__name__}: {e}", _KIND_SIM_DIVERGENCE)
      return None
    except Exception as e:  # pylint: disable=broad-exception-caught
      # Provider, credential, and network failures of the simulator are
      # infrastructure errors, never the agent's.
      self._fail(f"{type(e).__name__}: {e}", _KIND_SIM_ERROR)
      return None
    finally:
      self._user_sim_seconds += time.monotonic() - started
    return message

  def _system_error_reply(self) -> dict[str, Any]:
    return {
        "ok": True,
        "customer_message": None,
        "conversation_over": True,
        "note": (
            "The conversation ended because of a system error on the"
            " customer's side. There is nothing more to do."
        ),
    }

  # ── Operations ───────────────────────────────────────────────────────────

  async def start(self) -> dict[str, Any]:
    """Opens the conversation; the simulated user speaks first."""
    if self._opening is not None:
      return self._opening
    self._started = True
    message = await self._user_step("", "opening step")
    if message is None:
      self._opening = self._system_error_reply()
    elif user_simulator.STOP_SIGNAL in message:
      self._stopped = True
      self._over = True
      self._opening = {
          "ok": True,
          "customer_message": None,
          "conversation_over": True,
          "note": "The customer ended the conversation.",
      }
    else:
      self._turns.append({"role": "user", "content": message})
      self._opening = {
          "ok": True,
          "customer_message": message,
          "conversation_over": False,
      }
    return self._opening

  def _not_ready(self) -> dict[str, Any] | None:
    if not self._started:
      return {
          "ok": False,
          "error": "Run `crm start` first to hear from the customer.",
      }
    if self._over:
      return {
          "ok": False,
          "error": "The conversation has ended; nothing more can be done.",
      }
    return None

  async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Executes one domain tool and records it for grading."""
    blocked = self._not_ready()
    if blocked is not None:
      return blocked
    if self._registry.get_registered_tool(name) is None:
      # Upstream treats a call to a tool that does not exist as a model
      # fault: the task fails and the conversation ends.
      available = ", ".join(sorted(self._registry.tool_names))
      self._fail(
          f"HallucinatedToolError: Tool '{name}' not found in available"
          f" tools. Available tools: {available}",
          _KIND_HALLUCINATED_TOOL,
      )
      return {
          "ok": False,
          "error": (
              f"Unknown tool {name!r}. Calling a tool that does not exist"
              " ends the conversation."
          ),
      }
    execution = await self._registry.execute_with_status(name, arguments)
    detail = {
        "turn": self._assistant_turns,
        "name": name,
        "arguments": arguments,
        "result": execution.result,
        "ok": execution.ok,
    }
    self._tool_calls.append(detail)
    self._pending_calls.append(detail)
    return {"ok": True, "result": execution.result}

  async def say(self, text: str) -> dict[str, Any]:
    """Sends one assistant reply and returns the simulated user's answer."""
    blocked = self._not_ready()
    if blocked is not None:
      return blocked
    content = (text or "").strip() or _EMPTY_RESPONSE
    self._turns.append({
        "role": "assistant",
        "content": content,
        "tool_calls": self._pending_calls,
    })
    self._pending_calls = []
    self._assistant_turns += 1
    message = await self._user_step(
        content, f"step on turn {self._assistant_turns}"
    )
    if message is None:
      return self._system_error_reply()
    if user_simulator.STOP_SIGNAL in message:
      self._stopped = True
      self._over = True
      return {
          "ok": True,
          "customer_message": None,
          "conversation_over": True,
          "note": "The customer ended the conversation.",
      }
    if not message.strip():
      self._fail(
          "UserSimulatorError: empty user message after retries",
          _KIND_SIM_ERROR,
      )
      return self._system_error_reply()
    self._turns.append({"role": "user", "content": message})
    reply = {"ok": True, "customer_message": message}
    if self._assistant_turns >= self._max_turns:
      self._over = True
      reply["note"] = "The conversation reached its turn limit and has ended."
    reply["conversation_over"] = self._over
    reply["assistant_turns_left"] = self._max_turns - self._assistant_turns
    return reply

  def tools(self) -> dict[str, Any]:
    """Returns the domain's tool definitions."""
    definitions = [
        definition.model_dump(mode="json")["function"]
        for definition in self._registry.get_definitions()
    ]
    definitions.sort(key=lambda item: item["name"])
    return {"ok": True, "tools": definitions}

  async def _converse(self, operation) -> dict[str, Any]:
    """Runs `start` or `say` to completion, whoever is still listening."""
    async with self._lock:
      try:
        reply = await operation
        self._last_reply = reply
        return reply
      finally:
        self.write_trace()

  async def _wait_for_reply(self, operation) -> dict[str, Any]:
    """Starts `operation` and waits a bounded time for the customer."""
    self._in_flight = asyncio.ensure_future(self._converse(operation))
    try:
      return await asyncio.wait_for(
          asyncio.shield(self._in_flight), timeout=_REPLY_WAIT_SEC
      )
    except TimeoutError:
      return {
          "ok": True,
          "customer_is_replying": True,
          "note": (
              "The customer has not answered yet. Your message was"
              " delivered: do not send it again. Run `crm status` in a few"
              " seconds to read their answer."
          ),
      }

  async def handle(self, request: Mapping[str, Any]) -> dict[str, Any]:
    """Dispatches one client request; operations never interleave."""
    op = request.get("op")
    if op == "status":
      return self.status()
    if op == "tools":
      return self.tools()
    if self._replying():
      return {
          "ok": False,
          "error": (
              "The customer is still replying to your last message, so this"
              " was not done. Run `crm status` in a few seconds to read their"
              " answer."
          ),
      }
    if op == "start":
      if self._opening is not None:
        return self._opening
      return await self._wait_for_reply(self.start())
    if op == "say":
      text = request.get("text")
      if not isinstance(text, str):
        return {"ok": False, "error": "A reply text is required."}
      return await self._wait_for_reply(self.say(text))
    async with self._lock:
      try:
        if op == "call":
          name = request.get("name")
          arguments = request.get("arguments", {})
          if not isinstance(name, str) or not name:
            return {"ok": False, "error": "A tool name is required."}
          if not isinstance(arguments, dict):
            return {
                "ok": False,
                "error": "Tool arguments must be a JSON object.",
            }
          return await self.call(name, arguments)
        return {"ok": False, "error": f"Unknown operation {op!r}."}
      finally:
        self.write_trace()


async def _serve_connection(
    runtime: Runtime,
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
) -> None:
  """Answers one request per connection: one JSON line in, one out."""
  try:
    line = await reader.readline()
    try:
      request = json.loads(line)
      if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
      response = await runtime.handle(request)
    except (ValueError, asyncio.LimitOverrunError) as e:
      response = {"ok": False, "error": f"Malformed request: {e}"}
    writer.write(json.dumps(response, ensure_ascii=False).encode() + b"\n")
    await writer.drain()
  finally:
    writer.close()


async def serve(task_id: str, socket_path: str, trace_path: str) -> None:
  """Serves one task until the container stops."""
  domain, task, manifest = load_task(task_id)
  runtime = Runtime(domain, task, manifest, pathlib.Path(trace_path))
  path = pathlib.Path(socket_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.unlink(missing_ok=True)
  server = await asyncio.start_unix_server(
      lambda reader, writer: _serve_connection(runtime, reader, writer),
      path=str(path),
      limit=_MAX_REQUEST_BYTES,
  )
  # The agent's container may run as any user.
  path.chmod(0o666)
  async with server:
    await server.serve_forever()


def main() -> None:
  """Serves the task named by --task_id or CRM_TASK_ID."""
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--task_id", default=os.environ.get("CRM_TASK_ID"))
  parser.add_argument(
      "--socket", default=os.environ.get("CRM_SOCKET", DEFAULT_SOCKET)
  )
  parser.add_argument(
      "--trace", default=os.environ.get("CRM_TRACE", DEFAULT_TRACE)
  )
  args = parser.parse_args()
  if not args.task_id:
    parser.error("--task_id or CRM_TASK_ID is required")
  asyncio.run(serve(args.task_id, args.socket, args.trace))


if __name__ == "__main__":
  main()
