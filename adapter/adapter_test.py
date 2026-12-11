"""Tests for the CRM-Agent-Bench Harbor adapter.

Run from this directory, against a checkout of upstream at the pinned commit:

  export CRM_AGENT_BENCH_DIR=/path/to/crm-agent-bench
  uv run --with pytest --with pyyaml pytest adapter_test.py

Tests that need the checkout are skipped when CRM_AGENT_BENCH_DIR is unset.
"""

import json
import os
import pathlib
import tomllib

import adapter
import pytest

_UPSTREAM_ENV = "CRM_AGENT_BENCH_DIR"
_IMAGES = {
    "base": "crm-agent-bench-base:local",
    "agent": "crm-agent-bench-agent:local",
}
# Text that only the simulated customer and the grader may see.
_HIDDEN_KEYS = (
    "instruction",
    "expected_actions",
    "expected_args",
    "expected_order",
    "expected_response_semantic",
    "expected_state",
    "forbidden_state",
    "forbidden_actions",
    "forbidden_args",
)


@pytest.fixture(scope="module", name="upstream")
def _upstream() -> pathlib.Path:
  path = os.environ.get(_UPSTREAM_ENV)
  return adapter.resolve_repo_dir(pathlib.Path(path) if path else None)


@pytest.fixture(scope="module", name="loaded")
def _loaded(upstream):
  return adapter.load_tasks(upstream)


def _stage(
    upstream,
    loaded,
    tmp_path,
    task,
    *,
    user_model=adapter.DEFAULT_USER_MODEL,
    judge_model=adapter.DEFAULT_JUDGE_MODEL,
    agent_network_mode="allowlist",
    verifier_network_mode="allowlist",
):
  manifest, _ = loaded
  revision = adapter.repo_revision(upstream)
  environment_network_toml = adapter.render_network_toml(
      agent_network_mode, user_model, None, role="agent"
  )
  verifier_network_toml = adapter.render_verifier_network_toml(
      verifier_network_mode, judge_model, None
  )
  fields = adapter.domain_fields(
      upstream, manifest, task["domain"]
  ) | adapter.task_fields(
      task,
      manifest,
      _IMAGES,
      revision=revision,
      user_model=user_model,
      judge_model=judge_model,
      environment_network_toml=environment_network_toml,
      verifier_network_toml=verifier_network_toml,
  )
  task_dir = tmp_path / task["id"]
  adapter.write_task(
      task_dir,
      fields,
      adapter.contract(task, manifest, revision=revision),
  )
  return task_dir


def test_loads_the_frozen_benchmark(loaded):
  _, tasks = loaded
  assert len(tasks) == adapter.EXPECTED_TASK_COUNT
  assert [task["id"] for task in tasks] == sorted(task["id"] for task in tasks)
  counts = {}
  for task in tasks:
    counts[task["domain"]] = counts.get(task["domain"], 0) + 1
  assert counts == dict(adapter.EXPECTED_DOMAIN_COUNTS)


def test_every_task_has_a_positive_assertion(loaded):
  # The nop floor relies on this: an agent that does nothing can never pass.
  _, tasks = loaded
  for task in tasks:
    assert (
        task.get("expected_actions")
        or task.get("expected_args")
        or task.get("expected_order")
        or task.get("expected_response_semantic")
        or task.get("expected_state")
    ), task["id"]


def test_select_tasks():
  tasks = [
      {"id": "a1", "domain": "a"},
      {"id": "a2", "domain": "a"},
      {"id": "b1", "domain": "b"},
  ]
  select = adapter.select_tasks
  assert (
      select(tasks, task_ids=None, per_domain_limit=None, limit=None) == tasks
  )
  assert [
      task["id"]
      for task in select(tasks, task_ids=None, per_domain_limit=1, limit=None)
  ] == ["a1", "b1"]
  assert [
      task["id"]
      for task in select(
          tasks, task_ids=["b1", "a2"], per_domain_limit=None, limit=1
      )
  ] == ["a2"]
  with pytest.raises(SystemExit):
    select(tasks, task_ids=["nope"], per_domain_limit=None, limit=None)


def test_infer_judge_allowed_hosts():
  assert adapter.infer_judge_allowed_hosts("gpt-5-mini") == ["api.openai.com"]
  assert adapter.infer_judge_allowed_hosts("openai/gpt-5-mini") == [
      "api.openai.com"
  ]
  assert adapter.infer_judge_allowed_hosts("gemini/gemini-3.8-flash") == [
      "generativelanguage.googleapis.com"
  ]
  assert adapter.infer_judge_allowed_hosts("anthropic/claude-sonnet-4-6") == [
      "api.anthropic.com"
  ]
  assert adapter.infer_judge_allowed_hosts("vertex_ai/gemini-3.8-flash") == [
      "aiplatform.googleapis.com"
  ]


def test_task_directory_layout(upstream, loaded, tmp_path):
  _, tasks = loaded
  task = next(task for task in tasks if task["id"] == "cart_promo_and_apply_01")
  task_dir = _stage(upstream, loaded, tmp_path, task)
  files = sorted(
      path.relative_to(task_dir).as_posix()
      for path in task_dir.rglob("*")
      if path.is_file()
  )
  assert files == [
      "environment/docker-compose.yaml",
      "instruction.md",
      "task.toml",
      "tests/Dockerfile",
      "tests/contract.json",
      "tests/grade.py",
      "tests/test.sh",
  ]
  assert os.access(task_dir / "tests" / "test.sh", os.X_OK)
  for path in task_dir.rglob("*"):
    if path.is_file():
      assert "{{" not in path.read_text(), path

  config = tomllib.loads((task_dir / "task.toml").read_text())
  assert config["environment"]["docker_image"] == _IMAGES["agent"]
  assert config["environment"]["network_mode"] == "allowlist"
  assert config["environment"]["allowed_hosts"] == ["api.openai.com"]
  assert config["verifier"]["environment_mode"] == "separate"
  assert config["verifier"]["network_mode"] == "allowlist"
  assert config["verifier"]["allowed_hosts"] == ["api.openai.com"]
  assert config["verifier"]["env"]["JUDGE_MODEL"] == "gpt-5-mini"
  assert config["artifacts"] == [
      {"source": "/crm/out/trace.json", "service": "crm-runtime"}
  ]
  assert len(config["verifier"]["collect"]) == 1
  assert not config["metadata"]["semantic_judge"]
  assert _IMAGES["base"] in (task_dir / "tests" / "Dockerfile").read_text()
  compose = (task_dir / "environment" / "docker-compose.yaml").read_text()
  assert _IMAGES["base"] in compose
  assert 'CRM_TASK_ID: "cart_promo_and_apply_01"' in compose
  assert 'USER_LLM_MODEL: "gpt-5-mini"' in compose


def test_hidden_material_stays_out_of_the_agent_side(
    upstream, loaded, tmp_path
):
  _, tasks = loaded
  for task_id in ("cart_promo_and_apply_01", "payments_loan_001"):
    task = next(task for task in tasks if task["id"] == task_id)
    task_dir = _stage(upstream, loaded, tmp_path, task)
    contract = json.loads((task_dir / "tests" / "contract.json").read_text())
    for key in _HIDDEN_KEYS:
      assert contract.get(key) == task.get(key), key
    assert "initial_state" not in contract
    # The agent reads instruction.md; nothing under environment/ reaches its
    # container. Neither may carry the customer's goal or an assertion.
    agent_side = (task_dir / "instruction.md").read_text() + (
        task_dir / "environment" / "docker-compose.yaml"
    ).read_text()
    assert task["instruction"].strip() not in agent_side
    assert task_id not in (task_dir / "instruction.md").read_text()
    for criterion in task.get("expected_response_semantic") or []:
      assert criterion not in agent_side


def test_instruction_is_the_same_within_a_domain(upstream, loaded, tmp_path):
  _, tasks = loaded
  retail = [task for task in tasks if task["domain"] == "retail"][:2]
  texts = {
      (_stage(upstream, loaded, tmp_path, task) / "instruction.md").read_text()
      for task in retail
  }
  assert len(texts) == 1
  text = texts.pop()
  assert "crm start" in text and "## Operating policy" in text
  assert "crm say - <<'EOF'" in text
  assert "### Area:" in text


def test_images_require_pinned_opt_in():
  with pytest.raises(SystemExit):
    adapter.load_images("example.test/base:tag", None, require_pinned=True)
  images = adapter.load_images(
      "crm-agent-bench-base:local",
      "crm-agent-bench-agent:local",
      require_pinned=False,
  )
  assert images == {
      "base": "crm-agent-bench-base:local",
      "agent": "crm-agent-bench-agent:local",
  }
