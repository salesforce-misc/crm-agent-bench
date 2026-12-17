# CRM-Agent-Bench Harbor Adapter

Converts all **555 tasks** of Salesforce's **CRM-Agent-Bench**
([`salesforce-misc/crm-agent-bench`][upstream],
[arXiv:2610.32004](https://arxiv.org/abs/2610.32004)) into standalone
[Harbor](https://github.com/harbor-framework/harbor) tasks.

This adapter decomposes each task into **three isolated, interchangeable containers**:

```text
┌─────────────────────────┐    unix socket     ┌─────────────────────────────┐
│  Agent Container (main) │ ◄────────────────► │  crm-runtime Sidecar        │
│  - `crm` CLI only       │  (/crm/ipc/crm.sock)│  - Upstream tool world      │
│  - No backend state     │                    │  - Upstream user simulator  │
│  - No task contract     │                    │  - Writes /crm/out/trace.json│
└─────────────────────────┘                    └──────────────┬──────────────┘
                                                              │ collected artifact
                                                              ▼
                                               ┌─────────────────────────────┐
                                               │  Separate Verifier (tests/) │
                                               │  - Upstream graders + judge │
                                               │  - Writes reward.txt (0|1)  │
                                               │    and verdict.json         │
                                               └─────────────────────────────┘
```

Any Harbor-compatible agent can drive the tasks through the `crm` shell client,
while the customer's hidden script, live CRM state, and grading assertions stay
completely isolated from the agent container.

---

## Provenance

| Field | Value |
| :--- | :--- |
| Repository | [`salesforce-misc/crm-agent-bench`][upstream] (builds directly from this repository) |
| Benchmark | `2.6.0`, dataset `1.5.0` (`status: frozen`) |
| License | Apache-2.0 |
| Tasks | **555** across 9 domains (all upstream tasks, no exclusions): `retail` (95), `customer_support` (125), `field_service` (23), `itsm` (66), `payments` (73), `travel` (93), `onboarding` (41), `sales` (18), `marketing` (21) |
| Harbor requirement | `harbor >= 0.24.0` (uses `schema_version = "1.4"`, `environment_mode = "separate"`, and `[[verifier.collect]]`) |

[upstream]: https://github.com/salesforce-misc/crm-agent-bench

---

## Prerequisites

- **Docker** (with Docker Compose v2) or **Podman** (`CONTAINER_TOOL=podman`)
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- **Harbor CLI** (`harbor >= 0.24.0`): `pip install "harbor>=0.24.0"`
- An LLM API key for the simulated customer and semantic judge (defaults to
  upstream's `gpt-5-mini` via `OPENAI_API_KEY`; see
  [Swapping simulator and judge models](#swapping-simulator-and-judge-models))

---

## Quickstart

### 1. Build the two shared container images

```bash
./runtime/build_images.sh
```

This builds two local images and records them in `images.lock.json`:

- `crm-agent-bench-base`: this repository's benchmark and source code, locked
  dependencies verified by hash, and `runtime/crm_runtime` (used by the
  `crm-runtime` sidecar and the separate verifier).
- `crm-agent-bench-agent`: minimal Python image containing only the `crm` CLI
  and `tmux` (used by the agent's `main` container).

To push digest-pinned images to a container registry instead (for remote or
cluster runs):

```bash
./runtime/build_images.sh --registry ghcr.io/your-org --tag r1 --push
```

### 2. Generate the Harbor task directories

```bash
# Generate all 555 tasks (defaults to gpt-5-mini for user simulator & judge)
uv run --frozen python3 adapter.py --output ./datasets/crm-agent-bench

# Or generate a small stratified sample (e.g. 1 task per domain = 9 tasks)
uv run --frozen python3 adapter.py --output ./datasets/crm-agent-bench-sample --per-domain-limit 1
```

Useful generation flags:

- `--repo-dir /path/to/crm-agent-bench`: path to the repository root (defaults
  to the parent directory of `adapter/`).
- `--task-ids id1,id2`, `--per-domain-limit N`, `--limit N`: select a subset of
  tasks.
- `--user-model MODEL` / `--judge-model MODEL`: set any LiteLLM model string for
  the simulated customer and semantic judge.
- `--agent-network-mode {allowlist,public,no-network}`: defaults to `allowlist`
  (automatically scoped to the user-simulator model's API host so the
  `crm-runtime` sidecar can reach it while blocking general internet access).
  Pass `--agent-allowed-host HOST` (repeatable) if your container-side agent
  calls a different provider than `--user-model`, or use `public` for open
  outbound access.
- `--verifier-network-mode {allowlist,public}` and `--verifier-allowed-host HOST`:
  defaults to `allowlist` with the host automatically inferred from
  `--judge-model`.
- `--require-pinned-images`: enforce `@sha256:` digests on image references.

### 3. Run with Harbor

```bash
# Verify the 0% no-op floor (no API keys needed)
harbor run --config nop_job.yaml

# Run a 2-task smoke test
export OPENAI_API_KEY="sk-..."
harbor run --config smoke_job.yaml

# Run all 555 tasks
harbor run --config job.yaml
```

You can also run a single task directly:

```bash
harbor run \
  -p ./datasets/crm-agent-bench/account_outreach_warranty_01 \
  --agent terminus-2 \
  --model openai/gpt-5-mini
```

> **Podman note:** If running `harbor` against a rootless Podman socket
> (`DOCKER_HOST=unix:///run/user/$(id -u)/podman/podman.sock`), also set
> `DOCKER_BUILDKIT=0 COMPOSE_BAKE=false` so Docker Compose resolves locally
> built `crm-agent-bench-base` images from Podman's local store instead of
> pulling from Docker Hub.

---

## Swapping Simulator and Judge Models

Both the simulated customer (`crm-runtime`) and the semantic judge (`tests/grade.py`)
call upstream's LiteLLM client, so you can swap models at task-generation time:

```bash
# Example: Gemini via Gemini API
uv run --frozen python3 adapter.py \
  --output ./datasets/crm-agent-bench-gemini \
  --user-model gemini/gemini-3.5-flash-lite \
  --judge-model gemini/gemini-3.5-flash-lite

export GEMINI_API_KEY="..."
harbor run --config smoke_job.yaml
```

Environment variables forwarded to the runtime sidecar and verifier:

- `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`
- Optional role-specific overrides: `USER_LLM_API_KEY`, `USER_LLM_BASE_URL`,
  `JUDGE_LLM_API_KEY`, `JUDGE_LLM_BASE_URL`

---

## How Each Task Works

1. **Agent container (`main`)**: Starts with `instruction.md` (domain policy,
   reference guidance, and `crm` CLI usage) and zero access to hidden files.
   The agent interacts via five commands:
   - `crm start` — opens the conversation and prints the customer's opening message.
   - `crm tools [--names]` — lists the domain's CRM tools and JSON schemas.
   - `crm call TOOL '{"arg": "val"}'` (or `crm call TOOL - <<'EOF'`) — executes
     one live CRM tool call.
   - `crm say - <<'EOF'` — sends one reply and prints the customer's response.
   - `crm status` — shows turn counts and retrieves delayed customer replies if
     `crm start`/`crm say` returns `"customer_is_replying": true` after 20 s.
2. **Runtime sidecar (`crm-runtime`)**: Runs upstream's stateful tool
   environment and user simulator for the specific task ID, rewriting
   `/crm/out/trace.json` atomically after every operation.
3. **Separate verifier (`tests/`)**: After `main` stops, Harbor runs the
   `[[verifier.collect]]` hook (`crm_runtime.snapshot`) to finalize the trace,
   copies `/crm/out/trace.json` into a fresh verifier container, and runs
   `tests/grade.py` using upstream's exact graders (`harness.grading`,
   `harness.tools.state_validation`, `harness.semantic_grader`).
   - Writes `1` (strict pass) or `0` (fail) to `/logs/verifier/reward.txt`.
   - Writes full per-check diagnostics and semantic-judge evidence to
     `/logs/verifier/verdict.json`.
   - Exits non-zero without a reward file on infrastructure errors (e.g.,
     simulator or judge outage/timeout) so Harbor records a trial error rather
     than a silent `0`.

---

## Deviations from Upstream

| Aspect | Upstream | This Harbor Adapter |
| :--- | :--- | :--- |
| Agent scaffold | Built-in routed multi-agent graph (function calling) | Any Harbor agent via the `crm` CLI over the domain's full tool list |
| Agent guidance | Per-node specialist prompt selected by classifier | All domain node instructions consolidated into `instruction.md` alongside the domain policy |
| Agent time limit | 1200 s per task | 1800 s (accommodates shell-driven agents) |
| Long user-simulator replies | Synchronous await | Returns `"customer_is_replying": true` after 20 s so short agent shell timeouts do not lose replies; `crm status` retrieves the reply once ready |
| Conversation never started | N/A | Reward `0` (`NOT_STARTED`) |
| Infrastructure errors | Excluded from success-rate denominator | Exits non-zero with no reward file (Harbor trial error) |

Unchanged from upstream: all 555 tasks and seeds, all stateful tool worlds, the
30-turn limit, the 90-second user-simulator step timeout, and all deterministic
and semantic grading logic.

---

## Running Unit Tests

```bash
cd adapter
uv run --frozen --extra dev pytest -v adapter_test.py
```

---

## Citation

If you use CRM-Agent-Bench, please cite the original paper:

```bibtex
@article{banerjee2026crmagentbench,
  title={CRM-Agent-Bench: Benchmarking Tool-Using Agents in Stateful Enterprise Environments},
  author={Banerjee, Monojit and Lan, Zhujun and Cao, Defu},
  journal={arXiv preprint arXiv:2610.32004},
  year={2026}
}
```
