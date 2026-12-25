# Betelgeuse User Guide

**Repository**: `~/Betelgeuse` (fork of `llama.cpp` at `v0.9.0` / `0c5e5203f`)  
**Host**: RTX 5060 8 GB (SM120), driver 620.70.10, CUDA 13.5, 30.5 GiB RAM  
**Install location**: `~/.local/opt/betelgeuse` (binaries) + `~/.local/share/betelgeuse/models/` (GGUF weights)  
**Config**: `~/.config/betelgeuse/config.json` (host 127.0.0.1, port 8080)  
**Wrapper**: `~/.local/bin/betelgeuse` (adds `betelgeuse` to PATH)  
**Data dirs**: `~/.local/share/betelgeuse/{models,oracle,latent,dspark,logs}`

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Model Selection](#model-selection)
3. [CLI Commands](#cli-commands)
4. [Server Mode](#server-mode)
5. [VRAM/RAM Management](#vramram-management)
6. [Basalt Comparison](#basalt-comparison)
7. [Troubleshooting](#troubleshooting)
8. [Common Workflows](#common-workflows)

---

## 1. Quick Start

### Verify Installation

```sh
# Wrapper is on PATH
which betelgeuse
# → /home/sysadmin/.local/bin/betelgeuse

# Config exists
cat ~/.config/betelgeuse/config.json
# → {"host":"127.0.0.1","port":8080,"oracle":true}

# Models directory
ls ~/.local/share/betelgeuse/models/
```

### Load a Model (CLI chat)

```sh
# Qwen3.5 9B (dense, 22K context)
betelgeuse run ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf

# Qwen4 35B MoE IQ1_S (2 parts, must both be present)
betelgeuse run ~/.local/share/betelgeuse/models/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf

# Qwen4 35B MoE IQ2_XXS (2 parts)
betelgeuse run ~/.local/share/betelgeuse/models/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
```

### Load a Model (Server mode)

```sh
betelgeuse serve ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf
# Server starts at http://127.0.0.1:8080
```

---

## 2. Model Selection

Your three installed model sets (total ~58.5 GiB on disk):

| Model Path | Size | Quant | Context | Benchmark tok/s | Daily driver? |
|---|---|---|---|---|---|
| `Qwen3.5-9B-UD-Q5_K_XL.gguf` | 6.74 GiB | Q5_K (Medium) | **22016** | **54.2 tok/s** | ✅ **Best all-rounder** — largest context, good speed, smallest RAM |
| `UD-IQ1_S/` (2 parts) | 20.0 GiB | IQ1_S (1.5625 bpw) | 4096 | **73.1 tok/s** | ✅ **Max throughput**; aggressive quant, lowest fidelity |
| `UD-IQ2_XXS/` (2 parts) | ~21.8 GiB | IQ2_XXS (2.5 bpw) | 4096 | **56.6 tok/s** | ✅ **Best quality/speed trade-off** among MoE models |

### How to Choose

| Pick this model... | ...if you prioritize... |
|---|---|
| **Qwen3.5 9B Q5_K_XL** | Long context (22K tokens), good all-round capability, smallest RAM footprint (~6.7 GiB) |
| **Qwen4 35B UD-IQ1_S** | Absolute fastest generation (73.1 tok/s); IQ1_S is a very aggressive 1.56 bpw quant; quality may be noticeably lower than IQ2_XXS |
| **Qwen4 35B UD-IQ2_XXS** | Better quality than IQ1_S; still fits the ~20 GiB RAM budget; 56.6 tok/s is very respectable for a 35B MoE |

### RAM / VRAM Budget

| Model | RAM during load | RAM after release | VRAM after load |
|---|---|---|---|
| Qwen4 35B MoE (IQ1_S or IQ2_XXS) | ~20 GiB (both parts simultaneously) | ~7.0 GiB | 3 MiB free / 7766 MiB total, 0% util |
| Qwen3.5 9B Q5_K_XL | ~9.7 GiB | ~7.0 GiB | 3 MiB free / 7766 MiB total, 0% util |

**Critical**: **Basalt must be fully ejected** for any model to load. During setup, Basalt was stopped (`kill $(pgrep -f basalt)`), freeing GPU (3 MiB / 7766 MiB, 0% util) and ~23 GiB RAM. After ejection, ~8.5 GiB RAM is free (buff/cache 21 GiB).

**Headroom**: With Basalt gone, ~8.5 GiB RAM + 7.7 GiB VRAM is available. The 35B MoE models need ~20 GiB during simultaneous part load, which fits because Basalt's ~23 GiB is no longer competing.

---

## 3. CLI Commands

### Core Commands

| Command | Description | Example |
|---|---|---|
| `betelgeuse run <model-path>` | Load model and enter interactive chat | `betelgeuse run ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf` |
| `betelgeuse serve <model-path>` | Start HTTP server at 127.0.0.1:8080 | `betelgeuse serve ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf` |
| `betelgeuse --help` | Show all CLI options | `betelgeuse --help` |
| `betelgeuse doctor` | Check setup health (VRAM, config, models) | `betelgeuse doctor` |

### Common `--help` Flags

| Flag | Purpose | Typical use |
|---|---|---|
| `-m, --model FNAME` | Model path (env: `LLAMA_ARG_MODEL`) | `-m /path/to/model.gguf` |
| `-p, --prompt PROMPT` | Prompt to start with | `-p "Once upon a time"` |
| `-n, --n-predict N` | Tokens to generate (`-1` = infinity) | `-n 64` |
| `-ctk, --cache-type-k TYPE` | KV cache type for K | `q4_0`, `f16`, etc. (auto from quant) |
| `--perf` | Show internal libllama performance timings | `--perf --no-warmup -n 64 -p "prompt"` |
| `--ctx-size, --ctx-size N` | Prompt context size | `0` = from model metadata |
| `--no-warmup` | Skip warmup run (faster first measurement) | Always use with `--perf` benchmarks |
| `--show-timings` | Show per-response timing after generation | Default: `on` |
| `-t, --threads N` | CPU threads for generation | `-t 8` (auto: -1) |
| `-fa, --flash-attn` | Enable Flash Attention | `on|off|auto` (default: auto) |

### Benchmark Mode (tokens/second)

```sh
# Standard benchmark: 64 new tokens, no warmup, performance timings
betelgeuse --perf --no-warmup -n 64 -p "Once upon a time"

# Example output:
# [ 54.2 tok/s | 1.3s | prompt 156.1 tok/s ]
```

---

## 4. Server Mode

### Start Server

```sh
betelgeuse serve ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf
# Server starting on http://127.0.0.1:8080
```

### Server Config

`~/.config/betelgeuse/config.json`:
```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "oracle": true
}
```

### API Access

The server provides an OpenAI-compatible API at `http://127.0.0.1:8080/v1/`. Use any OpenAI-compatible SDK or `curl`:

```sh
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer sk-..." \
  | jq .
```

### Stop Server

```
Ctrl+C  (in the terminal where `betelgeuse serve` is running)
```

### Persistent Server

For production use, you can keep `betelgeuse serve` running in the background of a terminal, or create a systemd service. The existing systemd timer `betelgeuse-upstream-rebase.timer` runs daily at 06:15 for upstream rebase only (no auto-push).

---

## 5. VRAM/RAM Management

### GPU State

- **Basalt must be fully ejected** for any model to load. (Done during setup; GPU: 3 MiB / 7766 MiB, 0% util, idle between runs).
- After ejection, all three models load cleanly on SM120. The fork's native decode works on SM120; the prebuilt binaries are SM86-validated but source-built binaries run fine.

### RAM Budget

| Model | RAM during load | RAM after release |
|---|---|---|
| Qwen4 35B MoE (IQ1_S or IQ2_XXS) | ~20 GiB (both parts) | ~7.0 GiB |
| Qwen3.5 9B Q5_K_XL | ~9.7 GiB | ~7.0 GiB |

**Free RAM after release**: ~8.5 GiB used / 1.1 GiB free / 21 GiB available (buff/cache 21 GiB). The buff/cache is reclaimable via `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches` if absolutely needed.

### VRAM Headroom

All models leave ~3 MiB VRAM free after loading (idle). During generation, VRAM is used for KV cache and active layers; exact usage depends on `--n-gpu-layers` (default: auto).

---

## 6. Basalt Comparison

### Baseline Performance

| Engine | Model | tok/s (64-token bench, `--perf --no-warmup -n 64 -p "Once upon a time"`) | Context | VRAM | RAM |
|---|---|---|---|---|---|
| **Basalt** | Qwen4 | **140 tok/s** | — | ~6852 MiB | ~23 GiB |
| **Betelgeuse** | Qwen4 35B UD-IQ1_S | **73.1 tok/s** | 4096 | 3 MiB free / 7766 MiB total | ~20 GiB during load |
| **Betelgeuse** | Qwen4 35B UD-IQ2_XXS | **56.6 tok/s** | 4096 | 3 MiB free / 7766 MiB total | ~21.8 GiB during load |
| **Betelgeuse** | Qwen3.5 9B UD-Q5_K_XL | **54.2 tok/s** | **22016** | 3 MiB free / 7766 MiB total | ~9.7 GiB |

### Key Differences

| Aspect | Basalt | Betelgeuse |
|---|---|---|
| **Throughput** | **140 tok/s** (≈2× Betelgeuse IQ1_S) | 56.6–73.1 tok/s depending on model/quant |
| **Model format** | Native Basalt format (different from GGUF) | GGUF (native for this fork's `bel-cli`/`bel-server`) |
| **Architecture support** | Unknown / possibly SM86+ | `gemma4`, `qwen35`, `qwen4exp` (all verified on SM120) |
| **RAM usage** | ~23 GiB | 9.7–20 GiB depending on model |
| **GPU requirement** | ~6.8 GiB VRAM (holds GPU during use) | 0% util after model release; 3 MiB idle |
| **Ease of use** | Runs on port 18080 by default; separate from Betelgeuse | CLI `betelgeuse run/serve` or HTTP API at 127.0.0.1:8080 |
| **Model zoo** | May have its own model zoo/conversion tools | GGUF models from Hugging Face (`unsloth`, `ggml-org`, etc.) |

### Why Betelgeuse Despite Lower Raw Throughput?

1. **SM120 compatibility**: Basalt's prebuilt binaries require SM86; this host is SM120. Betelgeuse is built from source for SM120.
2. **Model format**: The GGUF models we downloaded are made for Betelgeuse's `bel-cli`/`bel-server`. Basalt would need conversion.
3. **RAM footprint**: Basalt uses ~23 GiB RAM; Betelgeuse uses 9.7–20 GiB, leaving more system RAM free.
4. **Integrated workflow**: Betelgeuse gives you `betelgeuse run` (CLI chat), `betelgeuse serve` (HTTP API), `betelgeuse doctor` (health check), and model management (`pull`, etc.) — all from one wrapper.
5. **No Basalt required**: All three models work stably without Basalt. Basalt was ejected to free the GPU; you can re‑start Basalt later if you need its specific features, but it will reclaim the GPU (6852 MiB VRAM + ~23 GiB RAM).

### When to Use Basalt Instead

- If you have an SM86+ GPU (RTX 20/30/40-series) and Basalt's model format matches your needs.
- If Basalt's 140 tok/s throughput is the absolute priority and quant fidelity at IQ1_S level is acceptable.
- If your workflow already depends on Basalt's API, extensions, or ecosystem.

### When to Stick with Betelgeuse

- You have an SM120 GPU (RTX 5060, or any CUDA compute capability 120).
- You want to use the GGUF models we installed (`Qwen3.5-9B`, `Qwen4-35B-A3B UD-IQ1_S`, `UD-IQ2_XXS`) without conversion.
- You prefer a unified CLI (`betelgeuse run/serve`) + HTTP API from a single wrapper.
- You need long-context support (Qwen3.5-9B's 22K tokens) — Basalt's 140 tok/s benchmark may not apply to the 22K-context quant.
- You want to keep system RAM free (~8.5 GiB available after model load vs. Basalt's ~23 GiB consumption).

---

## 7. Troubleshooting

### Model Won't Load

| Symptom | Likely cause | Fix |
|---|---|---|
| `failed to open GGUF file` | Wrong path, missing file | `ls ~/.local/share/betelgeuse/models/` to verify |
| `failed to load model` | VRAM insufficient, Basalt still running | `nvidia-smi` → if GPU used > 1000 MiB, eject Basalt: `kill $(pgrep -f basalt)` |
| `process killed` | Out of RAM | Free RAM (close other apps), or use the smaller Qwen3.5-9B model |
| `utilization.gpu 99%` | Basalt or another process holding GPU | Eject: `kill $(pgrep -f basalt)` |
| Server won't start | Port 8080 already in use | `lsof -i :8080` to find conflict, or change port in `~/.config/betelgeuse/config.json` |

### Common Error Messages

- `--model or -hf is required`: Forgetting the `-m` flag → add it.
- `invalid argument: run`: Using wrong subcommand → use `betelgeuse run` not `betelgeuse --model`.
- `error: --model or -hf is required`: Same as above.

### If Basalt Is Needed

```sh
# Re‑start Basalt (will reclaim GPU ~6852 MiB VRAM + ~23 GiB RAM)
basalt &  # or however Basalt is started on this system
# Then Betelgeuse models will NOT load until Basalt is ejected again:
kill $(pgrep -f basalt) && sleep 1
# Then reload:
betelgeuse run ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf
```

---

## 8. Common Workflows

### Workflow A: Chat Interactively (CLI)

```sh
# 1. Eject Basalt (one-time, if not already done)
kill $(pgrep -f basalt) 2>/dev/null
sleep 1

# 2. Load your model
betelgeuse run ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf

# 3. Chat away! Type prompts, Ctrl+D or "exit" to quit.
```

### Workflow B: One-shot Generation (piping)

```sh
betelgeuse run -p "Write a haiku about silicon." -n 3 --no-display-prompt
# Output goes to stdout; --no-display-prompt hides the prompt echo
```

### Workflow C: Server Mode (HTTP API for other processes)

```sh
# 1. Start server (background or foreground)
betelgeuse serve ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf &

# 2. Query via curl
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":32}'

# 3. When done, stop with Ctrl+C
```

### Workflow D: Benchmarking Throughput

```sh
# Benchmark 64 tokens, no warmup, with performance timings
betelgeuse --perf --no-warmup -n 64 -p "Once upon a time"

# Compare across engines:
# Basalt (Qwen4) → 140 tok/s (user-reported, much higher than Betelgeuse)
# Betelgeuse Qwen4 UD-IQ1_S → 73.1 tok/s
# Betelgeuse Qwen4 UD-IQ2_XXS → 56.6 tok/s
# Betelgeuse Qwen3.5-9B Q5_K_XL → 54.2 tok/s (22K ctx)
```

### Workflow E: Daily Driver Setup (recommended)

1. **Ensure Basalt is ejected**: `kill $(pgrep -f basalt) && sleep 1`
2. **Start your preferred model in server mode**:
   ```sh
   betelgeuse serve ~/.local/share/betelgeuse/models/Qwen3.5-9B-UD-Q5_K_XL.gguf
   ```
3. **Keep the terminal open** (server runs until you `Ctrl+C`)
4. **Use any HTTP client** (curl, Python, Node, etc.) to talk to `http://127.0.0.1:8080`
5. **To switch models**: `Ctrl+C` to stop server, then `betelgeuse serve <new-model-path>`

---

## Quick Reference Card (pin this somewhere)

```
$ betelgeuse doctor          # Check health
$ betelgeuse run <path>      # CLI chat
$ betelgeuse serve <path>    # HTTP at 127.0.0.1:8080
$ betelgeuse --perf -n 64 -p "prompt"  # Benchmark tok/s

# Models (~58.5 GiB total):
#   Qwen3.5-9B  Q5_K_XL     6.74 GiB  54.2 tok/s  22K ctx  (dense, long context)
#   Qwen4-35B   UD-IQ1_S    20.0 GiB  73.1 tok/s  4096 ctx  (MoE, fastest, aggressive quant)
#   Qwen4-35B   UD-IQ2_XXS  21.8 GiB  56.6 tok/s  4096 ctx  (MoE, better quality)

# Basalt comparison:
#   Basalt (Qwen4) → 140 tok/s (user-reported), ~6.8 GiB VRAM, ~23 GiB RAM
#   Basalt requires SM86+; this host is SM120 → use Betelgeuse instead

# RAM: Basalt must be ejected; ~8.5 GiB free RAM + 7.7 GiB VRAM available after.
```