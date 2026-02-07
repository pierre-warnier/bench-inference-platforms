# Benchmark: OpenVINO vs llama.cpp on Gemma 3 1B

CPU-only inference speed comparison between Intel's OpenVINO GenAI and llama.cpp on a real-world text-to-JSON extraction task.

## Why

Choosing an inference backend matters. OpenVINO promises optimized performance on Intel hardware, while llama.cpp is the portable default everyone reaches for. This benchmark answers: **how much does the runtime actually matter for the same model on the same CPU?**

Spoiler: it matters a lot — but speed isn't the whole story.

## What

- **Model:** Google Gemma 3 1B Instruct (INT4 quantization on both backends)
- **Task:** Structured JSON extraction from a product webpage ([books.toscrape.com](https://books.toscrape.com))
- **Backends:**
  - [llama.cpp](https://github.com/ggerganov/llama.cpp) via `llama-cpp-python` — Q4_K_M GGUF (mixed-precision k-quants)
  - [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) — int4_sym group128 (converted with `optimum-intel`, no calibration data)
- **Hardware:** Intel Core Ultra 7 265K (20 cores, Arrow Lake-S), 64 GB DDR5

Both quantization methods are the **standard/default** INT4 approach for their ecosystem — no special calibration datasets, no AWQ, no GPTQ. This is what a typical user gets out of the box.

## Results

### Speed

| Metric | llama.cpp | OpenVINO |
|---|---|---|
| **Avg tokens/sec** | 39.6 | **66.0** |
| **Peak tokens/sec** | 42.2 | **68.3** |
| **Consistency (stdev)** | 0.72s | **0.34s** |
| **Model load time** | **0.26s** | 7.15s |

**OpenVINO is 1.66x faster** in token throughput on this Intel CPU.

### Output quality

| Metric | llama.cpp | OpenVINO |
|---|---|---|
| **Valid JSON** | Yes (16 keys) | No (degenerates after ~11 keys) |
| **Tokens to complete** | 421 (hits EOS) | 1024+ (never hits EOS) |
| **Correct fields** | 16/18 requested | ~11 before degeneration |

llama.cpp's Q4_K_M quantization produces valid, complete JSON. OpenVINO's int4_sym generates correct JSON through the first ~11 fields, then degenerates into repetitive output (```` ``` ```` spam) and never produces an EOS token. This is a quantization quality difference — k-quants use mixed precision per block which preserves model quality better than uniform int4.

### Takeaways

1. **OpenVINO is 1.66x faster** in raw throughput on Intel CPUs. It leverages Arrow Lake's AVX-VNNI instructions.
2. **llama.cpp produces better output** with its default INT4 quantization. Q4_K_M > int4_sym for quality on this task.
3. **llama.cpp loads 27x faster** (0.26s vs 7.15s). Important for cold-start / serverless scenarios.
4. **OpenVINO requires careful tuning.** Without `PERFORMANCE_HINT="LATENCY"` and explicit thread count, performance drops to ~6 tok/s (10x worse). llama.cpp works well out of the box.

### Pitfalls discovered

- **OpenVINO `GenerationConfig()` defaults to `eos_token_id = -1`.** You must set `stop_token_ids` explicitly or the model may never stop.
- **OpenVINO auto-applies the chat template.** Passing raw `<start_of_turn>` tags causes double-wrapping. Pass plain user text.
- **OpenVINO GPU plugin doesn't support NVIDIA GPUs.** Fails with OpenCL error -30 on RTX 5060 Ti. Only Intel GPUs.
- **`stop_strings={"<end_of_turn>"}` kills generation immediately** because the pipeline's template emits that token.

## How to reproduce

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install llama-cpp-python openvino-genai "optimum[openvino]" huggingface-hub
```

### Download / convert models

```bash
# GGUF for llama.cpp
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('ggml-org/gemma-3-1b-it-GGUF', 'gemma-3-1b-it-Q4_K_M.gguf',
                local_dir='models/gemma-3-1b-it-gguf')
"

# OpenVINO INT4 (symmetric, no calibration data — default experience)
optimum-cli export openvino \
  --model google/gemma-3-1b-it \
  --weight-format int4 --sym --group-size 128 \
  models/gemma-3-1b-it-ov-int4
```

### Run benchmark

```bash
python benchmark.py
```

Results are printed to stdout and saved to `results.json`.

## Files

| File | Description |
|---|---|
| `benchmark.py` | Main benchmark script |
| `results.json` | Raw timing data from the last run |
| `diagnose_ov.py` | OpenVINO device/config diagnostic |
| `debug_ov.py` | Prompt format debugging for OpenVINO GenAI |
