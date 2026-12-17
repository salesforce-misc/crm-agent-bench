"""Grades one CRM-Agent-Bench trial with the upstream graders.

Reads the task contract (the upstream task's assertions) and the trace the
runtime sidecar recorded, and applies the upstream checks the way upstream
`harness.bench_runner` does: required actions, arguments, order, forbidden
actions and arguments, expected state, forbidden state, and the semantic
response judge. The reward is 1 when upstream's strict success is true and 0
otherwise; there is no partial credit.

Outputs in --out_dir:

*   `reward.txt`: 0 or 1, the only score.
*   `verdict.json`: every check's result and failures, upstream's status
    label, and the judge's audit record.

Upstream excludes infrastructure failures (user simulator, judge, timeouts)
from its success rate instead of scoring them. Here they leave no reward file
and exit nonzero, so Harbor records a trial error rather than a 0. The reward
files are removed before grading starts, so a crash does the same.

Runs in the verifier image (tests/Dockerfile), which provides the pinned
upstream checkout on PYTHONPATH.
"""

import argparse
import asyncio
import collections
from collections.abc import Mapping
import json
import os
import pathlib
import sys
import traceback
from typing import Any

_TRACE_SCHEMA_VERSION = 1
# Upper bound on the judge's wall time, well under [verifier].timeout_sec.
_JUDGE_BUDGET_SEC = 600.0


class CannotGradeError(Exception):
  """The trial cannot be scored; it is an error, not a 0."""


def _load_json(path: pathlib.Path, what: str) -> dict[str, Any]:
  try:
    value = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, ValueError) as e:
    raise CannotGradeError(
        f"{what} {path} is missing or unreadable: {e}"
    ) from e
  if not isinstance(value, dict):
    raise CannotGradeError(f"{what} {path} is not a JSON object")
  return value


def _judge_response(
    contract: Mapping[str, Any], trace: Mapping[str, Any]
) -> tuple[bool, list[str], dict[str, Any]]:
  """Runs the upstream semantic judge with the upstream settings."""
  # pylint: disable=g-import-not-at-top
  from harness import benchmark_spec
  from harness import semantic_grader
  from harness.llm import create_llm_client
  # pylint: enable=g-import-not-at-top

  model = os.environ.get("JUDGE_MODEL")
  if not model:
    raise CannotGradeError("JUDGE_MODEL must be set")
  defaults = benchmark_spec.executor_environment(
      benchmark_spec.executor_config(benchmark_spec.load_manifest())
  )
  provider = defaults["JUDGE_LLM_PROVIDER"]
  effort = defaults["JUDGE_LLM_REASONING_EFFORT"] or None
  config = semantic_grader.SemanticJudgeConfig(
      provider=provider,
      model=model,
      temperature=float(defaults["JUDGE_TEMPERATURE"]),
      max_tokens=int(defaults["JUDGE_MAX_TOKENS"]),
      max_attempts=int(defaults["JUDGE_MAX_ATTEMPTS"]),
      reasoning_effort=effort,
      prompt_version=defaults["JUDGE_PROMPT_VERSION"],
      endpoint_fingerprint="provider_default",
      cache_enabled=False,
  )
  judge = semantic_grader.SemanticJudge(
      create_llm_client(
          provider=provider,
          model=model,
          api_key=os.environ.get("JUDGE_LLM_API_KEY") or None,
          base_url=os.environ.get("JUDGE_LLM_BASE_URL") or None,
          reasoning_effort=effort,
      ),
      config,
  )
  outcome = asyncio.run(
      asyncio.wait_for(
          judge.grade(
              task_id=contract["id"],
              task_instruction=contract["instruction"],
              criteria=contract["expected_response_semantic"],
              turns=trace["turns"],
          ),
          timeout=_JUDGE_BUDGET_SEC,
      )
  )
  return outcome.passed, outcome.failures, outcome.audit


def grade(
    contract: Mapping[str, Any], trace: Mapping[str, Any]
) -> tuple[int, dict[str, Any]]:
  """Returns the reward (0 or 1) and the details for verdict.json."""
  # pylint: disable=g-import-not-at-top
  from harness import grading
  from harness.tools import state_validation
  # pylint: enable=g-import-not-at-top

  if "runtime_error" in trace:
    raise CannotGradeError(f"runtime sidecar: {trace['runtime_error']}")
  if trace.get("trace_schema_version") != _TRACE_SCHEMA_VERSION:
    raise CannotGradeError("unknown trace schema version")
  if trace.get("task_id") != contract["id"]:
    raise CannotGradeError(
        f"trace is for task {trace.get('task_id')!r}, not {contract['id']!r}"
    )

  details: dict[str, Any] = {
      "task_id": contract["id"],
      "domain": contract["domain"],
      "difficulty": contract.get("difficulty"),
      "capabilities": contract.get("capabilities", []),
      "num_turns": trace.get("num_turns"),
      "assistant_turns": trace.get("assistant_turns"),
      "stopped": trace.get("stopped"),
      "tools_called": trace.get("tools_called", []),
      "error": trace.get("error"),
      "error_kind": trace.get("error_kind"),
      "user_sim_model": trace.get("user_sim_model"),
      "judge_model": os.environ.get("JUDGE_MODEL"),
  }
  if not trace.get("started"):
    # The agent never opened the conversation. Upstream cannot produce this
    # state; nothing was attempted, so it is a failure, not an error.
    details["status"] = "NOT_STARTED"
    details["success"] = False
    return 0, details

  calls = trace["tool_calls_detail"]
  # Only successfully executed calls count toward required actions, arguments,
  # and order. Forbidden checks see every attempt.
  ok_calls = [call for call in calls if call.get("ok", True)]
  expected_actions = contract.get("expected_actions") or []
  remaining = collections.Counter(call["name"] for call in ok_calls)
  actions_matched = []
  for action in expected_actions:
    if remaining[action] > 0:
      actions_matched.append(action)
      remaining[action] -= 1
  action_pass = grading.compute_action_pass(expected_actions, actions_matched)
  checks: dict[str, bool | None] = {
      "state": None,
      "args": None,
      "response": None,
      "order": None,
      "collateral": None,
      "forbidden": None,
  }
  failures: dict[str, list[str]] = {}
  if not action_pass:
    missing = collections.Counter(expected_actions) - collections.Counter(
        actions_matched
    )
    failures["actions"] = [f"missing: {sorted(missing.elements())}"]

  if contract.get("expected_args"):
    checks["args"], failures["args"] = grading.match_expected_args(
        ok_calls,
        contract["expected_args"],
        mode=contract.get("expected_args_mode", "any"),
    )
  if contract.get("expected_order"):
    checks["order"], failures["order"] = grading.check_order(
        [call["name"] for call in ok_calls],
        contract["expected_order"],
        mode=contract.get("expected_order_mode", "subsequence"),
    )
  if contract.get("forbidden_actions") or contract.get("forbidden_args"):
    checks["forbidden"], failures["forbidden"] = grading.check_forbidden(
        calls,
        forbidden_actions=contract.get("forbidden_actions"),
        forbidden_args=contract.get("forbidden_args"),
    )
  if contract.get("expected_state"):
    checks["state"], failures["state"] = state_validation.validate_state(
        trace["final_state"], contract["expected_state"]
    )
  if contract.get("forbidden_state"):
    checks["collateral"], failures["collateral"] = (
        state_validation.validate_forbidden(
            trace["final_state"], contract["forbidden_state"]
        )
    )

  error = trace.get("error")
  error_kind = trace.get("error_kind")
  if contract.get("expected_response_semantic") and not error:
    try:
      checks["response"], failures["response"], details["response_judge"] = (
          _judge_response(contract, trace)
      )
    except CannotGradeError:
      raise
    except Exception as e:  # pylint: disable=broad-exception-caught
      already_failed = not action_pass or any(
          result is not None and not result for result in checks.values()
      )
      if not already_failed:
        raise CannotGradeError(
            f"semantic judge failed: {type(e).__name__}: {e}"
        ) from e
      # A deterministic check already failed, so the task fails whatever the
      # judge would have said. Record the outage instead of erroring.
      details["response_judge_error"] = f"{type(e).__name__}: {e}"

  success = grading.compute_task_success(
      error=error,
      action_pass=action_pass,
      state_passed=checks["state"],
      args_passed=checks["args"],
      response_passed=checks["response"],
      order_passed=checks["order"],
      collateral_passed=checks["collateral"],
      forbidden_passed=checks["forbidden"],
      error_kind=error_kind,
  )
  if success is None:
    raise CannotGradeError(f"infrastructure error during the trial: {error}")
  details.update(
      status=grading.compute_status_icon(
          error=error,
          stopped=bool(trace.get("stopped")),
          action_pass=action_pass,
          state_passed=checks["state"],
          args_passed=checks["args"],
          response_passed=checks["response"],
          order_passed=checks["order"],
          collateral_passed=checks["collateral"],
          forbidden_passed=checks["forbidden"],
          error_kind=error_kind,
      ),
      success=success,
      checks={"actions": action_pass, **checks},
      failures={name: items for name, items in failures.items() if items},
      expected_actions=expected_actions,
      actions_matched=actions_matched,
  )
  return (1 if success else 0), details


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--contract", type=pathlib.Path, required=True)
  parser.add_argument("--trace", type=pathlib.Path, required=True)
  parser.add_argument("--out_dir", type=pathlib.Path, required=True)
  args = parser.parse_args()

  args.out_dir.mkdir(parents=True, exist_ok=True)
  reward_txt = args.out_dir / "reward.txt"
  verdict_json = args.out_dir / "verdict.json"
  # Remove the 0 that test.sh wrote first: from here on, only a completed
  # grade leaves a reward.
  reward_txt.unlink(missing_ok=True)
  (args.out_dir / "reward.json").unlink(missing_ok=True)

  try:
    contract = _load_json(args.contract, "contract")
    trace = _load_json(args.trace, "trace")
    reward, details = grade(contract, trace)
  except CannotGradeError as e:
    details = {"status": "CANNOT_GRADE", "reason": str(e)}
    verdict_json.write_text(json.dumps(details, indent=2) + "\n")
    print(f"cannot grade: {e}", file=sys.stderr)
    return 2
  except Exception:  # pylint: disable=broad-exception-caught
    details = {"status": "GRADER_CRASH", "reason": traceback.format_exc()}
    verdict_json.write_text(json.dumps(details, indent=2) + "\n")
    traceback.print_exc()
    return 3
  verdict_json.write_text(
      json.dumps(details, indent=2, ensure_ascii=False, default=str) + "\n"
  )
  reward_txt.write_text(f"{reward}\n")
  print(f"{details['status']}: reward {reward}")
  return 0


if __name__ == "__main__":
  sys.exit(main())
