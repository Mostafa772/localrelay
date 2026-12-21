# localrelay

Zero-dependency **contract-first hybrid orchestrator**: one cheap cloud planning call (via **OpenRouter** by default) breaks an objective into small file tasks with a shared contract, a pool of **small local LLMs** (any OpenAI-compatible server: `llama.cpp`, Ollama, LM Studio, vLLM) writes them in parallel along the dependency graph, deterministic local checks gate every file, and only what keeps failing is escalated to the cloud, within an optional token/USD budget.

Includes a built-in **Hybrid vs. Cloud-Only benchmark** so you can measure real token savings, cost, wall time, and pass rates on your own hardware.

## Real Benchmark (GPU-less 16 GB Laptop)

Hardware: AMD Ryzen 7 5800U (8c/16t), 13.86 GB usable RAM, no dedicated GPU.  
Objective: *"Build a simple offline Pomodoro timer with HTML, CSS, and JS."*  
Local worker: `Qwen3.5-4B-Q4_K_M` (`llama.cpp`, CPU AVX2).  
Cloud planner: `gemini-3.8-flash` (measured before the switch to OpenRouter; any provider works now).

| Metric | Hybrid (Planner + Local) | Cloud-Only (`gemini-3.8-flash`) |
| :--- | :---: | :---: |
| **Wall time** | 982.9 s (~16.4 min) | 199.6 s (~3.3 min) |
| **Cloud API calls** | **1** | 4 |
| **Cloud input tokens** | 326 | 1,765 |
| **Cloud output tokens** | 1,125 | 2,108 |
| **Total cloud tokens** | **1,451** | **3,873** |
| **Local tokens offloaded** | **3,333** | 0 |
| **Tasks (local / cloud / escalated)** | **3 / 0 / 0** | 0 / 3 / 0 |
| **Checks passed / failed** | **3 / 0** | 2 / 1 |

- **62.5% fewer cloud tokens (2,422 saved)**, and the local 4B model passed syntax and cross-file HTML→JS ID checks on the first attempt with zero escalations.
- **Trade-off:** ~5× slower wall time on a CPU-only laptop—ideal for overnight batch jobs, strict API budgets, and local-first workflows. *(Note: the cloud-only baseline in this initial run truncated `app.js` due to default reasoning tokens; `hybrid_benchmark.py` now sets `reasoning_effort: "low"`, `max_tokens >= 4096`, and 1 retry for a fair baseline.)*

## Files

- `relay.py` — The hybrid relay: cloud plan → parallel local workers over the `depends_on` DAG → checks → escalation. Supports `--resume`, `--plan`, `--no-escalate`, and cloud budget caps.
- `hybrid_benchmark.py` — Runs the same plan hybrid and cloud-only and writes a side-by-side report (tokens, USD cost, wall time, escalations, pass rates).
- `orchestrator.py` — Preset-driven overnight runner (`obsidian`, `code_docs`, `code_plan`, `webapp`) with checkpointing (`state.json`), parallel workers, repetition detection, syntax checks, sleep prevention (Windows/macOS/Linux), `STOP` file halt, and optional `--review` by the cloud model.
- `llm.py` — Shared provider-agnostic client: provider presets, worker pool config, usage/cost accounting and budgets.
- `checks.py` — Built-in verification (JS/Python syntax, HTML structure, CSS braces, JSON, JS↔HTML ID cross-check incl. `querySelector`) plus pluggable command checks from config. Missing checkers are reported as *skipped*, never silently passed.
- `presets.json` — Editable task presets (prompts, file globs, chunk sizes, `max_tokens`, `temperature`).
- `localrelay.example.json` — Example config: cloud provider/model, local worker pool, budget, extra checks.
- `sample-webapp-tasks.json` — Example 3-file Pomodoro timer task queue.

## Quick Start

Requires Python 3.10+ (stdlib only, no `pip install`) and a local OpenAI-compatible server (default `http://127.0.0.1:8080/v1/chat/completions`).

### 1. Get a cloud key (OpenRouter by default)
```bash
export OPENROUTER_API_KEY="sk-or-..."   # PowerShell: $env:OPENROUTER_API_KEY = "sk-or-..."
```
Default model: `z-ai/glm-5.3-flash` (very cheap, 1M context). Other good picks (prices change, check openrouter.ai/models):

| Model | Why |
| :--- | :--- |
| `z-ai/glm-5.3-flash` | Default. Around $0.04 in / $0.18 out per 1M tokens. |
| `deepseek/deepseek-v4.1-flash-1017` | Cheap and strong at code. |
| `openai/gpt-6-luna` | Cheap, reliable JSON plans. |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Free tier (rate limited, about 20 req/min and 200 req/day). |

Use another provider with `--cloud-provider gemini|openai`, or any OpenAI-compatible URL with `--cloud-url URL --cloud-key-env MY_KEY`.

### 2. Run the hybrid relay
```bash
python relay.py \
  --objective "Build a simple offline Pomodoro timer with HTML, CSS, and JS." \
  --output ./out-pomodoro \
  --max-cloud-usd 0.05
```
Add `--resume` to continue an interrupted run with the same plan, or `--plan plan.json` to skip planning entirely.

### 3. Run the Hybrid vs. Cloud-Only benchmark
```bash
python hybrid_benchmark.py \
  --objective "Build a simple offline Pomodoro timer with HTML, CSS, and JS." \
  --output ./out-benchmark \
  --cloud-model z-ai/glm-5.3-flash
```
Results go to `out-benchmark/benchmark_report.md` and `benchmark_results.json`.

### 4. Run the overnight orchestrator (local only, optional cloud review)
```bash
python orchestrator.py \
  --preset obsidian \
  --input "/path/to/your/obsidian-vault" \
  --output "./out-obsidian" \
  --objective "Summarize each note and extract action items." \
  --dry-run
```
Remove `--dry-run` to execute. Add `--review --max-cloud-usd 0.20` to have the cloud model check each draft. Create an empty `STOP` file inside `--output` to halt cleanly, and re-run the same command to resume.

## Parallel and multi-machine workers

Workers are plain HTTP endpoints, so you can scale from a laptop to a LAN:

- **One model, several slots:** start `llama-server -np 4` and pass `--concurrency 4`. Worth it on a GPU or Apple Silicon; on a CPU-only laptop keep `1` (slots share memory bandwidth).
- **Several machines:** repeat `--local-api` (or list `workers` in `localrelay.json`) and they drain the same queue in parallel. Presets `llamacpp`, `ollama`, `lmstudio` expand to their default URLs.

```bash
python relay.py --objective "..." --local-api llamacpp --local-api http://192.168.1.20:8080/v1/chat/completions --concurrency 2
```

Copy `localrelay.example.json` to `localrelay.json` to set the cloud model, worker pool, budget and extra checks (e.g. `ruff`, `eslint`, `pytest`) once. CLI flags override the file.

## Quality gates

Syntax checks alone let a broken app pass, so every task also carries:

- **`must_contain`**: 2-4 exact snippets from the planner that wire files together (e.g. `timer.onTick(`, `<script src="app.js"`). A missing one fails the check, is fed back to the local model, then escalated. Matching ignores whitespace and quote style.
- **`acceptance`**: short plain-language requirements shown to the worker and the reviewer.
- **Full dependency files**: small dependencies are passed to the local model in full, not just as a summary, so it uses the exact API.
- **Final review**: after all files pass, one cloud call sees the whole project, fixes cross-file bugs and adds polish. Changed files are re-checked and reverted if they break a check. It typically costs well under a tenth of a cent; skip it with `--no-review`. The benchmark runs it on both sides.

The planner is also asked for a short design brief and a basic quality bar (visual states, completion feedback, keyboard shortcuts, responsive layout, accessibility).

## Slow machines

Local workers stream their output, so the per-request timeout (`--timeout` in the orchestrator, `timeout` per worker in config, default 1200 s) only fires when the model goes silent, not when a slow CPU takes a long time on a big file. A progress line (`... index.html: ~120 tok in 300s (0.40 tok/s)`) is printed every minute. If a worker's server is unreachable, its task goes straight to the cloud without wasting retries. Set `"stream": false` on a worker if your server doesn't support streaming.

Tip: a 4B model needs its weights in RAM. If tokens/s drops far below your usual speed, close memory-hungry apps; on Windows, clicking inside the console can also pause the run (QuickEdit), so press Enter to resume.

## Roadmap

- Adaptive re-planning (split stuck subtasks into smaller ones before escalating)
- More verification packs (`pytest` runner, Markdown/link checks for Obsidian, headless browser smoke tests)
- Specialized workers by tag (e.g. a coder model and a docs model on different ports)
- Cost-aware model routing (cheap cloud model first, stronger one only for repeat failures)

## License

MIT
