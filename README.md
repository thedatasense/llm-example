# SurgAI · AI Basics Live MLX & Interactive UI Demos

Interactive, chat-style UI demos for **"AI Basics: LLMs, harnesses, and agents"** — powered by **real local Apple MLX models** running natively on Apple Silicon unified memory (with a zero-setup Offline Demo Engine fallback).

## Quick Start (Live Apple MLX on Apple Silicon)

Start the local Apple MLX inference & context-inspection server:

```bash
.venv/bin/python mlx_server.py
```

Then open **http://127.0.0.1:8765** in your browser.

The app automatically detects the running MLX server and loads a matched **Raw Pre-trained Base** + **Instruction Fine-Tuned** pair:

| Pair | Step 1 · Raw Pre-trained Base | Step 2 · Instruction Fine-Tuned | Footprint |
| --- | --- | --- | --- |
| **Qwen 2.5 · 3B** *(Default)* | `mlx-community/Qwen2.5-3B-4bit` | `mlx-community/Qwen2.5-3B-Instruct-4bit` | ~1.8 GB each |
| **Qwen 2.5 · 1.5B** | `mlx-community/Qwen2.5-1.5B-4bit` | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` | ~1.0 GB each |
| **Qwen 2.5 · 7B** | `mlx-community/Qwen2.5-7B-4bit` | `mlx-community/Qwen2.5-7B-Instruct-4bit` | ~4.2 GB each |

*(No Python? You can also double-click `index.html` directly in Finder to run the instant Offline Demo Engine.)*

## What You Can Show Live

### 1. Pre-trained (Raw Base) vs. Instruction Fine-Tuned
- Pick a **Raw Base Model** (Step 1) and its matching **Instruction Fine-Tuned** version (Step 2) in the Apple MLX Pair Bar.
- Watch the live **Token Sampling Stage** pull sampled tokens from the Top-5 softmax distribution into the growing context tape one after another.
- Toggle **Inspect Exact Context** to show the exact input strings and token counts side-by-side.

### 2. What’s in Context? — The Mission Dossier
- Chat live with the MLX Instruction Fine-Tuned model on the left while inspecting the **real context window** on the right:
  - **Dossier**: Stacked context bar (`Instructions` | `Documents` | `Conversation` | `Answer`), editable System Instructions, toggleable RAG files (`SOP-402`, `Project Atlas`, `OR Calibration Log`), **⚠ Demo Hallucination → Fix with RAG**, and **Outside the Window**.
  - **Tokens**: Real BPE token pieces + integer token IDs from the loaded MLX tokenizer.
  - **Chat Template**: Exact raw prompt string produced by `tokenizer.apply_chat_template(...)`.
  - **Raw JSON**: Exact stateless `messages` array sent on every turn.

### 3. How Models Hold Knowledge
- **Meaning as Geometry**: Live 2D PCA Concept Space Map from real 2,048-dim `Qwen2.5-3B` hidden states, with Country → Capital relationship vectors and custom word plotting.
- **Live Weight Memory Probe**: Compares sharp recall on known facts against flat uncertainty on unseen private facts.

### 4. Reasoning (Chain of Thought)
- Compares **Standard (Direct Answer)** vs. **Step-by-Step Reasoning (Chain of Thought)** side-by-side on the exact same live MLX model, showing accuracy improvements alongside extra token and latency tradeoffs.

## Scaling Up with Apple MLX Distributed Inference
This demo runs 4-bit models on a single Apple Silicon Mac via `mlx-lm`. For much larger models (70B–671B+) that exceed one Mac's unified memory, Apple MLX supports multi-Mac tensor/pipeline parallelism over Thunderbolt RDMA (`mx.distributed` / `mlx.launch --backend jaccl`):
- Reference: [Exploring LLMs with MLX and the Neural Accelerators / Distributed Inference](https://machinelearning.apple.com/research/mlx-distributed-inference)
