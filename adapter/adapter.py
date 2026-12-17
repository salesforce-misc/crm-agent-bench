"""Converts Salesforce CRM-Agent-Bench into Harbor task directories.

CRM-Agent-Bench (https://github.com/salesforce-misc/crm-agent-bench) has 555
multi-turn tasks in nine CRM domains. In each task a simulated customer talks
to the agent, the agent operates a stateful tool world, and the task passes
only when every check the task declares passes (tool calls, arguments, order,
final state, forbidden effects, and an LLM-judged response).

Each generated Harbor task has three isolated components:

*   The agent's container (`main`): a shell with the `crm` client and no
    access to the backend state, customer script, or grading contract.
*   A `crm-runtime` sidecar (`environment/docker-compose.yaml`) that hosts the
    upstream tool world and user simulator for the task, and records the trace.
*   A separate verifier (`tests/`) that grades the collected trace using
    upstream's own grading code.

This script only reads upstream's YAML and writes task files; it never imports
or runs upstream code directly (that happens inside the sandbox containers
built by `runtime/build_images.sh`).

Usage:
  ./runtime/build_images.sh
  uv run --frozen python3 adapter.py --output ./datasets/crm-agent-bench
  uv run --frozen python3 adapter.py --output ./datasets/smoke --per-domain-limit 1
"""

import argparse
from collections.abc import Mapping, Sequence
import json
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

import yaml

# Repository metadata.
UPSTREAM = "https://github.com/salesforce-misc/crm-agent-bench"

# Upstream defaults to gpt-5-mini for both the simulated user and the semantic
# judge. Override with --user-model / --judge-model (any LiteLLM model string,
# e.g. gpt-5-mini, gemini/gemini-3.8-flash, anthropic/claude-sonnet-4-6).
DEFAULT_USER_MODEL = "gpt-5-mini"
DEFAULT_JUDGE_MODEL = "gpt-5-mini"

EXPECTED_DOMAIN_COUNTS: Mapping[str, int] = {
    "retail": 95,
    "customer_support": 125,
    "field_service": 23,
    "itsm": 66,
    "payments": 73,
    "travel": 93,
    "onboarding": 41,
    "sales": 18,
    "marketing": 21,
}
EXPECTED_TASK_COUNT = 555
DOMAIN_TITLES: Mapping[str, str] = {
    "retail": "Retail",
    "customer_support": "Customer Support",
    "field_service": "Field Service",
    "itsm": "IT Service Management",
    "payments": "Payments",
    "travel": "Travel",
    "onboarding": "Onboarding",
    "sales": "Sales",
    "marketing": "Marketing",
}

# What the agent must never see: the simulated customer's goal and the
# assertions. `instruction` is the customer's persona, not the agent's prompt.
CONTRACT_KEYS = (
    "id",
    "domain",
    "difficulty",
    "capabilities",
    "instruction",
    "expected_actions",
    "expected_args",
    "expected_args_mode",
    "expected_order",
    "expected_order_mode",
    "expected_response_semantic",
    "expected_state",
    "forbidden_state",
    "forbidden_actions",
    "forbidden_args",
)
KNOWN_TASK_KEYS = frozenset(CONTRACT_KEYS) | {"initial_state"}

ADAPTER_DIR = pathlib.Path(__file__).resolve().parent
TEMPLATE_DIR = ADAPTER_DIR / "template"
IMAGES_LOCK = ADAPTER_DIR / "images.lock.json"
# Template files with `{{name}}` placeholders. Everything else under
# template/ is copied byte for byte.
RENDERED_FILES = frozenset({
    "task.toml",
    "instruction.md",
    "environment/docker-compose.yaml",
    "tests/Dockerfile",
})
_TASK_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class _UniqueKeyLoader(yaml.SafeLoader):
  """Safe YAML loader that rejects duplicate mapping keys, as upstream does."""


def _construct_unique_mapping(loader, node, deep=False):
  mapping = {}
  for key_node, value_node in node.value:
    key = loader.construct_object(key_node, deep=deep)
    if key in mapping:
      raise ValueError(
          f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}"
      )
    mapping[key] = loader.construct_object(value_node, deep=deep)
  return mapping


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def _load_yaml(path: pathlib.Path) -> Any:
  return yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)


def infer_judge_allowed_hosts(judge_model: str) -> list[str]:
  """Returns the default egress allowlist host(s) for a LiteLLM judge model."""
  lower = judge_model.lower()
  if lower.startswith("gemini/"):
    return ["generativelanguage.googleapis.com"]
  if lower.startswith(("vertex_ai/", "vertex/")):
    return ["aiplatform.googleapis.com"]
  if lower.startswith("anthropic/"):
    return ["api.anthropic.com"]
  if lower.startswith("openai/") or "/" not in lower:
    return ["api.openai.com"]
  return []


def render_network_toml(
    mode: str,
    model: str,
    explicit_hosts: Sequence[str] | None,
    *,
    role: str,
) -> str:
  """Returns network_mode (and allowed_hosts) TOML lines for env or verifier."""
  if mode in ("public", "no-network"):
    return f'network_mode = "{mode}"'
  hosts = list(explicit_hosts) if explicit_hosts else infer_judge_allowed_hosts(
      model
  )
  if not hosts:
    raise SystemExit(
        f"Cannot infer an egress allowlist host for {role} model {model!r};"
        f" pass --{role}-allowed-host HOST or --{role}-network-mode public."
    )
  return (
      'network_mode = "allowlist"\n'
      f"allowed_hosts = {json.dumps(hosts)}"
  )


def render_verifier_network_toml(
    mode: str, judge_model: str, explicit_hosts: Sequence[str] | None
) -> str:
  """Returns the [verifier] network_mode (and allowed_hosts) TOML lines."""
  return render_network_toml(
      mode, judge_model, explicit_hosts, role="verifier"
  )


def default_repo_dir() -> pathlib.Path:
  """Returns the enclosing crm-agent-bench repository root."""
  candidate = ADAPTER_DIR.parent
  if (candidate / "benchmark" / "benchmark.yaml").is_file():
    return candidate
  raise SystemExit(
      f"Could not find benchmark/benchmark.yaml in {candidate};"
      " pass --repo-dir PATH."
  )


def resolve_repo_dir(repo_dir: pathlib.Path | None) -> pathlib.Path:
  """Validates and returns the crm-agent-bench repository directory."""
  resolved = repo_dir if repo_dir is not None else default_repo_dir()
  if not (resolved / "benchmark" / "benchmark.yaml").is_file():
    raise SystemExit(
        f"{resolved} does not contain benchmark/benchmark.yaml"
    )
  return resolved


def repo_revision(repo_dir: pathlib.Path) -> str:
  """Returns the current git HEAD commit of repo_dir, or 'local'."""
  try:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
  except (OSError, subprocess.CalledProcessError):
    return "local"


def load_tasks(
    upstream_dir: pathlib.Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
  """Returns the manifest and every task, sorted by task id."""
  manifest = _load_yaml(upstream_dir / "benchmark" / "benchmark.yaml")
  if manifest.get("status") != "frozen" or manifest.get("task_set") != "base":
    raise SystemExit("upstream manifest is not the frozen base task set")
  if set(manifest["domains"]) != set(EXPECTED_DOMAIN_COUNTS):
    raise SystemExit(f"unexpected domains: {sorted(manifest['domains'])}")
  tasks = []
  for domain, spec in manifest["domains"].items():
    domain_tasks = _load_yaml(upstream_dir / spec["tasks"])["tasks"]
    if len(domain_tasks) != EXPECTED_DOMAIN_COUNTS[domain]:
      raise SystemExit(
          f"{domain}: {len(domain_tasks)} tasks, expected"
          f" {EXPECTED_DOMAIN_COUNTS[domain]}"
      )
    for task in domain_tasks:
      task_id = task.get("id")
      if not isinstance(task_id, str) or not _TASK_ID_RE.fullmatch(task_id):
        raise SystemExit(f"{domain}: task id {task_id!r} is not portable")
      if task.get("domain") != domain:
        raise SystemExit(f"{task_id}: declares domain {task.get('domain')!r}")
      unknown = set(task) - KNOWN_TASK_KEYS
      if unknown:
        raise SystemExit(f"{task_id}: unknown task keys {sorted(unknown)}")
      if not task.get("instruction"):
        raise SystemExit(f"{task_id}: no instruction")
      tasks.append(task)
  ids = [task["id"] for task in tasks]
  if len(set(ids)) != len(ids) or len(ids) != EXPECTED_TASK_COUNT:
    raise SystemExit(
        f"expected {EXPECTED_TASK_COUNT} unique tasks, got {len(ids)}"
    )
  return manifest, sorted(tasks, key=lambda task: task["id"])


def select_tasks(
    tasks: Sequence[dict[str, Any]],
    *,
    task_ids: Sequence[str] | None,
    per_domain_limit: int | None,
    limit: int | None,
) -> list[dict[str, Any]]:
  """Returns the tasks to generate, keeping the sorted order."""
  selected = list(tasks)
  if task_ids:
    known = {task["id"] for task in tasks}
    missing = sorted(set(task_ids) - known)
    if missing:
      raise SystemExit(f"unknown task ids: {missing}")
    selected = [task for task in selected if task["id"] in set(task_ids)]
  if per_domain_limit:
    seen: dict[str, int] = {}
    kept = []
    for task in selected:
      seen[task["domain"]] = seen.get(task["domain"], 0) + 1
      if seen[task["domain"]] <= per_domain_limit:
        kept.append(task)
    selected = kept
  if limit:
    selected = selected[:limit]
  return selected


def render_policy(text: str) -> str:
  """Returns a policy file without its top-level heading."""
  lines = text.strip().splitlines()
  if lines and lines[0].startswith("# "):
    lines = lines[1:]
  return "\n".join(lines).strip()


def render_guidance(agent_config: Mapping[str, Any]) -> str:
  """Flattens the upstream reference agent's prompts into one section.

  Upstream runs a router with one specialist node per area, and each node sees
  only its own instructions and tools. A generic Harbor agent is a single
  agent, so it gets every node's instructions. Several task assertions test
  rules that are stated only there.
  """
  parts = [
      str(agent_config["system_prompt"]).strip(),
      (
          "The guidance below is organized by area of work. It was written for"
          " a team of specialists, each responsible for one area with its own"
          " tools. You handle every area yourself: where it says to route or"
          " hand off to another specialist or topic, continue with that area's"
          " guidance."
      ),
  ]
  for name, node in agent_config["nodes"].items():
    title = name.replace("__", " / ").replace("_", " ")
    parts.append(f"### Area: {title}")
    if node.get("description"):
      parts.append(str(node["description"]).strip())
    if node.get("instructions"):
      parts.append(str(node["instructions"]).rstrip())
  return "\n\n".join(parts)


def domain_fields(
    upstream_dir: pathlib.Path, manifest: Mapping[str, Any], domain: str
) -> dict[str, str]:
  """Returns the instruction.md fields shared by a domain's tasks."""
  spec = manifest["domains"][domain]
  return {
      "domain_title": DOMAIN_TITLES[domain],
      "policy": render_policy(
          (upstream_dir / spec["policy"]).read_text(encoding="utf-8")
      ),
      "guidance": render_guidance(
          _load_yaml(upstream_dir / spec["reference_agent"])
      ),
      "max_turns": str(manifest["executor"]["max_turns"]),
  }


def task_fields(
    task: Mapping[str, Any],
    manifest: Mapping[str, Any],
    images: Mapping[str, str],
    *,
    revision: str,
    user_model: str,
    judge_model: str,
    environment_network_toml: str,
    verifier_network_toml: str,
) -> dict[str, str]:
  """Returns the per-task `{{name}}` substitutions."""
  return {
      "task_id": task["id"],
      "domain": task["domain"],
      "difficulty": str(task.get("difficulty") or "unknown"),
      "capabilities_toml": json.dumps(list(task.get("capabilities") or [])),
      "semantic_judge_toml": (
          "true" if task.get("expected_response_semantic") else "false"
      ),
      "upstream": UPSTREAM,
      "upstream_commit": revision,
      "benchmark_version": str(manifest["benchmark_version"]),
      "dataset_version": str(manifest["dataset_version"]),
      "user_model": user_model,
      "judge_model": judge_model,
      "base_image": images["base"],
      "agent_image": images["agent"],
      "environment_network_toml": environment_network_toml,
      "verifier_network_toml": verifier_network_toml,
  }


def contract(
    task: Mapping[str, Any], manifest: Mapping[str, Any], *, revision: str
) -> dict[str, Any]:
  """Returns the grading contract written to tests/contract.json."""
  result = {key: task[key] for key in CONTRACT_KEYS if key in task}
  result["benchmark_version"] = str(manifest["benchmark_version"])
  result["dataset_version"] = str(manifest["dataset_version"])
  result["upstream_commit"] = revision
  return result


def _render(text: str, fields: Mapping[str, str], path: pathlib.Path) -> str:
  def substitute(match: re.Match[str]) -> str:
    name = match.group(1)
    if name not in fields:
      raise KeyError(f"{path}: no value for placeholder {{{{{name}}}}}")
    return fields[name]

  return _PLACEHOLDER_RE.sub(substitute, text)


def write_task(
    task_dir: pathlib.Path,
    fields: Mapping[str, str],
    task_contract: Mapping[str, Any],
) -> None:
  """Writes one Harbor task directory from TEMPLATE_DIR."""
  for src in sorted(TEMPLATE_DIR.rglob("*")):
    if src.is_dir():
      continue
    rel = src.relative_to(TEMPLATE_DIR).as_posix()
    dst = task_dir / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    if rel in RENDERED_FILES:
      text = _render(src.read_text(encoding="utf-8"), fields, src)
      dst.write_text(text, encoding="utf-8")
    else:
      dst.write_bytes(src.read_bytes())
    shutil.copymode(src, dst)
  (task_dir / "tests" / "contract.json").write_text(
      json.dumps(task_contract, indent=2, sort_keys=True, ensure_ascii=False)
      + "\n",
      encoding="utf-8",
  )


def load_images(
    base_image: str | None,
    agent_image: str | None,
    *,
    require_pinned: bool,
) -> dict[str, str]:
  """Returns the image references stamped into every task."""
  lock = json.loads(IMAGES_LOCK.read_text(encoding="utf-8"))
  images = {
      "base": base_image or lock["base"],
      "agent": agent_image or lock["agent"],
  }
  if require_pinned:
    for name, reference in images.items():
      if "@sha256:" not in reference:
        raise SystemExit(f"{name} image {reference!r} is not pinned by digest")
  return images


def generate(args: argparse.Namespace, argv: Sequence[str]) -> int:
  """Writes the selected tasks and returns their count."""
  output: pathlib.Path = args.output
  if output.exists() and any(output.iterdir()):
    raise SystemExit(f"--output {output} is not empty")
  repo_dir = resolve_repo_dir(args.repo_dir)
  revision = repo_revision(repo_dir)
  manifest, tasks = load_tasks(repo_dir)
  selected = select_tasks(
      tasks,
      task_ids=args.task_ids,
      per_domain_limit=args.per_domain_limit,
      limit=args.limit,
  )
  images = load_images(
      args.base_image,
      args.agent_image,
      require_pinned=args.require_pinned_images,
  )
  environment_network_toml = render_network_toml(
      args.agent_network_mode,
      args.user_model,
      args.agent_allowed_host,
      role="agent",
  )
  verifier_network_toml = render_verifier_network_toml(
      args.verifier_network_mode,
      args.judge_model,
      args.verifier_allowed_host,
  )
  output.mkdir(parents=True, exist_ok=True)
  per_domain: dict[str, dict[str, str]] = {}
  for task in selected:
    domain = task["domain"]
    if domain not in per_domain:
      per_domain[domain] = domain_fields(repo_dir, manifest, domain)
    fields = per_domain[domain] | task_fields(
        task,
        manifest,
        images,
        revision=revision,
        user_model=args.user_model,
        judge_model=args.judge_model,
        environment_network_toml=environment_network_toml,
        verifier_network_toml=verifier_network_toml,
    )
    write_task(
        output / task["id"],
        fields,
        contract(task, manifest, revision=revision),
    )
  counts: dict[str, int] = {}
  for task in selected:
    counts[task["domain"]] = counts.get(task["domain"], 0) + 1
  provenance = {
      "upstream": UPSTREAM,
      "revision": revision,
      "benchmark_version": str(manifest["benchmark_version"]),
      "dataset_version": str(manifest["dataset_version"]),
      "adapter": "crm-agent-bench",
      "argv": list(argv),
      "task_count": len(selected),
      "upstream_task_count": len(tasks),
      "tasks_per_domain": dict(sorted(counts.items())),
      "user_sim_model": args.user_model,
      "judge_model": args.judge_model,
      "agent_network_mode": args.agent_network_mode,
      "verifier_network_mode": args.verifier_network_mode,
      "images": images,
  }
  (output / "adapter_provenance.json").write_text(
      json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
  )
  return len(selected)


def main(argv: Sequence[str]) -> None:
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--output", required=True, type=pathlib.Path, help="Dataset directory."
  )
  parser.add_argument(
      "--repo-dir",
      "--upstream-dir",
      dest="repo_dir",
      type=pathlib.Path,
      default=None,
      help=(
          "Path to the crm-agent-bench repository root. Defaults to the parent"
          " directory of this adapter."
      ),
  )
  parser.add_argument(
      "--limit", type=int, default=None, help="Only the first N tasks."
  )
  parser.add_argument(
      "--per-domain-limit",
      type=int,
      default=None,
      help="Only the first N tasks of each domain.",
  )
  parser.add_argument(
      "--task-ids",
      type=lambda value: [item for item in value.split(",") if item],
      default=None,
      help="Comma-separated upstream task ids.",
  )
  parser.add_argument(
      "--user-model",
      default=DEFAULT_USER_MODEL,
      help="LiteLLM model string for the simulated customer.",
  )
  parser.add_argument(
      "--judge-model",
      default=DEFAULT_JUDGE_MODEL,
      help="LiteLLM model string for the semantic response judge.",
  )
  parser.add_argument(
      "--agent-network-mode",
      choices=("allowlist", "public", "no-network"),
      default="allowlist",
      help=(
          "Network mode for the compose environment. `allowlist` (default)"
          " allows only the user-simulator model's API host so the crm-runtime"
          " sidecar can reach it while blocking general internet access."
      ),
  )
  parser.add_argument(
      "--agent-allowed-host",
      action="append",
      default=None,
      help=(
          "Override the compose environment egress allowlist host (repeatable)."
          " By default inferred from --user-model."
      ),
  )
  parser.add_argument(
      "--verifier-network-mode",
      choices=("allowlist", "public"),
      default="allowlist",
      help=(
          "Network mode for the separate verifier container. `allowlist` allows"
          " only the judge model's API host."
      ),
  )
  parser.add_argument(
      "--verifier-allowed-host",
      action="append",
      default=None,
      help=(
          "Override the verifier egress allowlist host (repeatable). By default"
          " inferred from --judge-model."
      ),
  )
  parser.add_argument("--base-image", default=None)
  parser.add_argument("--agent-image", default=None)
  parser.add_argument(
      "--require-pinned-images",
      action="store_true",
      help="Require @sha256: digests on both base and agent image references.",
  )
  args = parser.parse_args(argv)
  count = generate(args, argv)
  print(f"Wrote {count} tasks to {args.output}")


if __name__ == "__main__":
  main(sys.argv[1:])
