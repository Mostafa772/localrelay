# localrelay

Zero-dependency, **general-purpose hybrid orchestrator**. Describe any job in plain language, optionally with a folder to work on. One cheap cloud planning call (via **OpenRouter** by default) decides how to split it into small tasks, a pool of **small local LLMs** (any OpenAI-compatible server: `llama.cpp`, Ollama, LM Studio, vLLM) does them, deterministic local checks gate every file, and what keeps failing is escalated to the cloud, within an optional token/USD budget. There are no modes or presets to pick.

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

> These numbers come from the first prototype. The planner prompt, checks and final review have changed since then and use more cloud tokens (two later Pomodoro runs used 13k to 15k). Run `hybrid_benchmark.py` for current numbers.

- **62.5% fewer cloud tokens (2,422 saved)**, and the local 4B model passed syntax and cross-file HTML→JS ID checks on the first attempt with zero escalations.
- **Trade-off:** ~5× slower wall time on a CPU-only laptop—ideal for overnight batch jobs, strict API budgets, and local-first workflows. *(Note: the cloud-only baseline in this initial run truncated `app.js` due to default reasoning tokens; `hybrid_benchmark.py` now sets `reasoning_effort: "low"`, `max_tokens >= 4096`, and 1 retry for a fair baseline.)*

## Files

- `relay.py` — The one command: cloud plan → local workers over the `depends_on` DAG → checks → escalation → final review.
- `outline.py` — Class and function names per code file (Python, JS/TS, Java, C#, Go, Rust and others).
- `sources.py` — Input folders: file listing for the planner, one-task-per-file expansion, splitting long files.
- `hybrid_benchmark.py` — Runs the same plan hybrid and cloud-only and writes a side-by-side report (tokens, USD cost, wall time, escalations, pass rates).
- `llm.py` — Shared provider-agnostic client: provider presets, worker pool config, usage/cost accounting and budgets.
- `checks.py` — Built-in verification (JS/Python syntax, HTML structure, CSS braces, JSON, JS↔HTML ID cross-check incl. `querySelector`) plus pluggable command checks from config. Missing checkers are reported as *skipped*, never silently passed.
- `localrelay.example.json` — Example config: cloud provider/model, local worker pool, budget, extra checks.
- `evals/` — Five varied jobs with sample files and pass criteria, and the runner that scores them.
- `tests/` — End-to-end tests against a fake server: `python -m unittest discover tests`.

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

### 2. Describe a job
```bash
# Build something
python relay.py --objective "Build a simple offline Pomodoro timer with HTML, CSS, and JS." --output ./out-pomodoro

# Work through a folder
python relay.py --objective "Summarize each note, then make one list of all open action items" --input ./notes --output ./out-notes
python relay.py --objective "Write short docs for every Python file, plus an overview" --input ./my-project --output ./out-docs
```
- `--plan-only` shows the plan before anything runs; add `--resume` to run it.
- `--resume` continues an interrupted run and skips finished tasks (pass the same `--input`). `--plan plan.json` reuses a plan.
- `--max-cloud-usd 0.05` or `--max-cloud-tokens` caps cloud use.
- Create an empty `STOP` file in the output folder to stop after the current tasks. Delete it and use `--resume` to continue.

### Your files stay local
With `--input`, the planner sees **file names, sizes and a code outline, never contents**. The outline lists class, function and parameter names only: no code bodies, comments, strings or default values. It is saved as `outline.txt` in the output folder so you can see exactly what was sent. `--no-outline` turns it off, and `--outline-chars` limits its size. Local workers also get the outline of other files that the file they are working on mentions.

Tasks that read your files, and anything built from their results, run only on local workers: they are not escalated or sent to the final review. If a local worker can't do one, it is reported as failed. Pass `--allow-cloud-inputs` to let the cloud help with them.

Input files are only read; results go to `--output`. Hidden files, dependency/build folders, binaries, files over 1 MB and names that look like secrets (`*.env`, `*.key`, `*secret*`, ...) are skipped. Files longer than `--chunk-chars` (default 6000) are worked through in parts for text outputs. For code outputs an over-long input fails with a clear error instead of being cut.

### 3. Run the Hybrid vs. Cloud-Only benchmark
```bash
python hybrid_benchmark.py \
  --objective "Build a simple offline Pomodoro timer with HTML, CSS, and JS." \
  --output ./out-benchmark \
  --cloud-model z-ai/glm-5.3-flash
```
Results go to `out-benchmark/benchmark_report.md` and `benchmark_results.json`.

## Test on varied jobs

Changes are judged on a fixed set of five different jobs (an app, code documentation, combining notes, unit tests, an article), not on one example. Each job runs through `relay.py` and as one plain cloud prompt, so the report shows whether the relay really saves tokens and what it costs in quality and time.
```bash
python evals/run.py --output out-evals
```
It writes `report.md`, and running it again continues where it stopped. Add `--run-generated-tests` to execute the unit tests the models wrote. Jobs and pass criteria are in `evals/jobs.json`.

## Parallel and multi-machine workers

Workers are plain HTTP endpoints, so you can scale from a laptop to a LAN:

- **One model, several slots:** start `llama-server -np 4` and pass `--concurrency 4`. Worth it on a GPU or Apple Silicon; on a CPU-only laptop keep `1` (slots share memory bandwidth).
- **Several machines:** repeat `--local-api` (or list `workers` in `localrelay.json`) and they drain the same queue in parallel. The short names `llamacpp`, `ollama`, `lmstudio` expand to their default URLs.

```bash
python relay.py --objective "..." --local-api llamacpp --local-api http://192.168.1.20:8080/v1/chat/completions --concurrency 2
```

Copy `localrelay.example.json` to `localrelay.json` to set the cloud model, worker pool, budget and extra checks (e.g. `ruff`, `eslint`, `pytest`) once. CLI flags override the file.

## Quality gates

Syntax checks alone let a broken app pass, so every task also carries:

- **`must_contain`**: up to 4 exact snippets from the planner that wire files together (e.g. `timer.onTick(`, `<script src="app.js"`). A missing one fails the check, is fed back to the local model, then escalated. Matching ignores whitespace and quote style.
- **`acceptance`**: short plain-language requirements shown to the worker and the reviewer.
- **Full dependency files**: small dependencies are passed to the local model in full, not just as a summary, so it uses the exact API.
- **Links**: relative links between generated Markdown files are repaired automatically.
- **Final review**: after all files pass, one cloud call sees the whole project, fixes cross-file bugs and adds polish. Changed files are re-checked and reverted if they break a check. It adds noticeably to cloud tokens because it reads every file; skip it with `--no-review`. The benchmark runs it on both sides.

For software with a user interface, the planner is also asked for a short design brief and a basic quality bar.

## Slow machines

Local workers stream their output, so the per-request timeout (`timeout` per worker in config, default 1200 s) only fires when the model goes silent, not when a slow CPU takes a long time on a big file. A progress line (`... index.html: ~120 tok in 300s (0.40 tok/s)`) is printed every minute. If a worker's server is unreachable, its task goes straight to the cloud without wasting retries (unless it uses your input files). Set `"stream": false` on a worker if your server doesn't support streaming.

Tip: a 4B model needs its weights in RAM. If tokens/s drops far below your usual speed, close memory-hungry apps; on Windows, clicking inside the console can also pause the run (QuickEdit), so press Enter to resume.

## Roadmap

- Adaptive re-planning (split stuck subtasks into smaller ones before escalating)
- More verification packs (`pytest` runner, Markdown/link checks for Obsidian, headless browser smoke tests)
- Specialized workers by tag (e.g. a coder model and a docs model on different ports)
- Cost-aware model routing (cheap cloud model first, stronger one only for repeat failures)

## License

MIT
