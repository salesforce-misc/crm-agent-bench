"""Health check and end-of-trial snapshot for the runtime sidecar.

`--ping` is the container health check. Without it, this is the
`[[verifier.collect]]` hook: Harbor runs it in the sidecar after the agent's
container has stopped, and then collects the trace as a sidecar artifact. The
server rewrites the trace after every operation, so the hook only stamps it as
finalized; when the trace is missing or unreadable it writes a `runtime_error`
record, which the grader reports as a trial error instead of a score.

Standard library only.
"""

import argparse
import json
import os
import pathlib
import socket
import sys
import time
from typing import Any

DEFAULT_SOCKET = "/crm/ipc/crm.sock"
DEFAULT_TRACE = "/crm/out/trace.json"


def request(
    socket_path: str, payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
  """Sends one request to the runtime server and returns its response."""
  with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
    client.settimeout(timeout)
    client.connect(socket_path)
    client.sendall(json.dumps(payload).encode() + b"\n")
    chunks = []
    while chunk := client.recv(65536):
      chunks.append(chunk)
  return json.loads(b"".join(chunks))


def _server_alive(socket_path: str) -> bool:
  try:
    return bool(request(socket_path, {"op": "status"}, timeout=5.0)["ok"])
  except (OSError, ValueError, KeyError):
    return False


def finalize(trace_path: pathlib.Path, socket_path: str) -> dict[str, Any]:
  """Stamps the trace as finalized, or replaces it with an error record."""
  alive = _server_alive(socket_path)
  try:
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    if not isinstance(trace, dict):
      raise ValueError("trace is not a JSON object")
  except (OSError, ValueError) as e:
    trace = {"runtime_error": f"trace is missing or unreadable: {e}"}
  trace["finalized"] = {"at": time.time(), "server_alive": alive}
  trace_path.parent.mkdir(parents=True, exist_ok=True)
  temp_path = trace_path.with_name(trace_path.name + ".tmp")
  temp_path.write_text(json.dumps(trace, ensure_ascii=False), encoding="utf-8")
  os.replace(temp_path, trace_path)
  return trace


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--socket", default=os.environ.get("CRM_SOCKET", DEFAULT_SOCKET)
  )
  parser.add_argument(
      "--out", default=os.environ.get("CRM_TRACE", DEFAULT_TRACE)
  )
  parser.add_argument("--ping", action="store_true")
  args = parser.parse_args()
  if args.ping:
    return 0 if _server_alive(args.socket) else 1
  trace = finalize(pathlib.Path(args.out), args.socket)
  return 1 if "runtime_error" in trace else 0


if __name__ == "__main__":
  sys.exit(main())
