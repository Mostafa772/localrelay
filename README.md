# localrelay

Zero-dependency **contract-first hybrid orchestrator**: a cloud planner breaks an objective into sized subtasks with a shared contract, assigns boilerplate and scoped files to a **small local LLM** (via any OpenAI-compatible server like `llama.cpp`, Ollama, or LM Studio), runs deterministic local checks, and escalates only what fails.

Includes a built-in **Hybrid vs. Cloud-Only benchmark** so you can measure real token savings, wall time, and pass rates on your own hardware.

## Real Benchmark (GPU-less 16 GB Laptop)

Hardware: AMD Ryzen 7 5800U (8c/16t), 13.86 GB usable RAM, no dedicated GPU.  
Objective: *"Build a simple offline Pomodoro timer with HTML, CSS, and JS."*  
Local worker: `Qwen3.5-4B-Q4_K_M` (`llama.cpp`, CPU AVX2).  
Cloud planner: `gemini-3.8-flash`.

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

- `orchestrator.py` — Preset-driven overnight runner (`obsidian`, `code_docs`, `code_plan`, `webapp`) with checkpointing (`state.json`), repetition detection, syntax checks, sleep prevention, `STOP` file halt, and optional `--gemini-review`.
- `hybrid_benchmark.py` — Cloud task-assigner + shared contract runner and side-by-side Hybrid vs. Cloud-Only benchmark.
- `presets.json` — Editable task presets (prompts, file globs, chunk sizes, `max_tokens`, `temperature`).
- `sample-webapp-tasks.json` — Example 3-file Pomodoro timer task queue.

## Quick Start

Requires Python 3.10+ (stdlib only, no `pip install` needed) and any local OpenAI-compatible server running at `http://127.0.0.1:8080/v1/chat/completions`.

### 1. Run the Overnight Orchestrator (local only)
```bash
python orchestrator.py \
  --preset obsidian \
  --input "/path/to/your/obsidian-vault" \
  --output "./out-obsidian" \
  --objective "Summarize each note and extract action items." \
  --dry-run
```
Remove `--dry-run` to execute. Create an empty `STOP` file inside `--output` to halt cleanly, and re-run the same command to resume.

### 2. Run the Hybrid vs. Cloud-Only Benchmark
```bash
export GEMINI_API_KEY="your-api-key"   # PowerShell: $env:GEMINI_API_KEY = "your-api-key"
python hybrid_benchmark.py \
  --objective "Build a simple offline Pomodoro timer with HTML, CSS, and JS." \
  --output "./out-benchmark" \
  --gemini-model gemini-3.8-flash
```
Results are saved to `out-benchmark/benchmark_report.md` and `out-benchmark/benchmark_results.json`.

## Roadmap

- Provider-agnostic planner config (Gemini, OpenAI, OpenRouter, etc.)
- Parallel worker pool (`ThreadPoolExecutor` over `depends_on` DAG) for multi-slot GPUs and LAN setups
- Pluggable verification packs (`pytest`, linters, Markdown/link checks, headless browser checks)
- Adaptive re-planning (split stuck subtasks on failure)

## License

MIT
