"""
Benchmark: OpenVINO vs llama.cpp on Gemma 3 1B
Task: Text-to-JSON information extraction from a product webpage
Source: books.toscrape.com (demo scraping site)
"""

import time
import json
import statistics
import sys
import os

# Sample webpage content (from books.toscrape.com - a scraping test site)
WEBPAGE_TEXT = """
Product Page: "A Light in the Attic" by Shel Silverstein

Price: £51.77 (incl. tax)
Availability: In stock (22 available)
Product Type: Books
UPC: a897fe39b1053632
Number of Reviews: 0

Description:
It's hard to imagine a world without A Light in the Attic. This now-classic collection of poetry and
drawings from Shel Silverstein celebrates its 20th anniversary with this special edition. Silverstein's
humorous and creative verse can amuse the dowdiest of adults, and his drawings always find the
funniest bone. When it first came out in 1981, reviewers raved about the book's unique mix of
wordplay and wit, earning it a place on bestseller lists for years. The book has sold over 5 million
copies worldwide and has been translated into more than 30 languages. This special anniversary edition
includes 12 never-before-seen poems and a foreword by the author's estate. The hardcover edition
features gilded edges, a silk ribbon bookmark, and a collector's slipcase. Originally published by
Harper & Row (now HarperCollins), this edition is ISBN 978-0-06-123456-7. Recommended for ages 6
and up, but truly for readers of all ages.

Breadcrumb: Home > Books > Poetry > A Light in the Attic
Star Rating: 3 out of 5
"""

USER_INSTRUCTION = """Extract structured information from this product webpage into JSON format.
Return ONLY a raw JSON object (no markdown, no code fences, no explanation).
Fields: title, author, price, currency, availability, stock_count, product_type, upc, num_reviews, star_rating, description_summary (max 2 sentences), publisher, isbn, recommended_age, copies_sold, languages_translated, special_features, category_path.

Webpage content:
""" + WEBPAGE_TEXT

# Raw Gemma 3 chat template for llama.cpp (which doesn't auto-apply templates)
LLAMACPP_PROMPT = (
    "<start_of_turn>user\n"
    + USER_INSTRUCTION
    + "<end_of_turn>\n"
    "<start_of_turn>model\n"
)

NUM_RUNS = 5
MAX_TOKENS = 1024


def benchmark_llamacpp(model_path: str) -> dict:
    """Benchmark llama.cpp backend."""
    from llama_cpp import Llama

    print("\n" + "=" * 60)
    print("BENCHMARKING: llama.cpp (llama-cpp-python)")
    print("=" * 60)

    print("Loading model...")
    t0 = time.perf_counter()
    llm = Llama(
        model_path=model_path,
        n_ctx=2048,
        n_threads=os.cpu_count(),
        verbose=False,
    )
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s")

    results = {
        "backend": "llama.cpp",
        "load_time_s": load_time,
        "runs": [],
    }

    for i in range(NUM_RUNS):
        print(f"  Run {i+1}/{NUM_RUNS}...", end=" ", flush=True)
        t_start = time.perf_counter()
        output = llm(
            LLAMACPP_PROMPT,
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            stop=["<end_of_turn>", "<eos>"],
            echo=False,
        )
        t_end = time.perf_counter()

        total_time = t_end - t_start
        completion_tokens = output["usage"]["completion_tokens"]
        prompt_tokens = output["usage"]["prompt_tokens"]
        tokens_per_sec = completion_tokens / total_time if total_time > 0 else 0
        text = output["choices"][0]["text"]

        run_data = {
            "run": i + 1,
            "total_time_s": total_time,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": tokens_per_sec,
        }
        results["runs"].append(run_data)
        print(f"{total_time:.2f}s | {completion_tokens} tokens | {tokens_per_sec:.1f} tok/s")

    results["last_output"] = text
    del llm
    return results


def benchmark_openvino(model_dir: str) -> dict:
    """Benchmark OpenVINO GenAI backend."""
    import openvino_genai as ov_genai

    print("\n" + "=" * 60)
    print("BENCHMARKING: OpenVINO GenAI")
    print("=" * 60)

    # OpenVINO GenAI LLMPipeline auto-applies the chat template,
    # so we pass the plain user instruction (not raw template).
    print("Loading model (LATENCY mode, all threads)...")
    t0 = time.perf_counter()
    pipe = ov_genai.LLMPipeline(model_dir, "CPU",
        INFERENCE_NUM_THREADS=os.cpu_count(),
        PERFORMANCE_HINT="LATENCY")
    load_time = time.perf_counter() - t0
    print(f"Model loaded in {load_time:.2f}s")

    config = ov_genai.GenerationConfig()
    config.max_new_tokens = MAX_TOKENS
    config.temperature = 0.0
    config.do_sample = False
    config.stop_token_ids = {1, 106}  # Gemma 3 EOS tokens

    results = {
        "backend": "OpenVINO",
        "load_time_s": load_time,
        "runs": [],
    }

    # Warmup run
    print("  Warmup run...", end=" ", flush=True)
    warmup_config = ov_genai.GenerationConfig()
    warmup_config.max_new_tokens = 10
    warmup_config.do_sample = False
    pipe.generate("Hello", warmup_config)
    print("done")

    for i in range(NUM_RUNS):
        print(f"  Run {i+1}/{NUM_RUNS}...", end=" ", flush=True)

        class TokenCounter(ov_genai.StreamerBase):
            def __init__(self):
                super().__init__()
                self.token_count = 0

            def put(self, token_id):
                self.token_count += 1
                return False

            def end(self):
                pass

        counter = TokenCounter()

        t_start = time.perf_counter()
        output = pipe.generate(USER_INSTRUCTION, config, counter)
        t_end = time.perf_counter()

        total_time = t_end - t_start
        completion_tokens = counter.token_count
        tokens_per_sec = completion_tokens / total_time if total_time > 0 else 0
        text = str(output)

        run_data = {
            "run": i + 1,
            "total_time_s": total_time,
            "completion_tokens": completion_tokens,
            "tokens_per_sec": tokens_per_sec,
        }
        results["runs"].append(run_data)
        print(f"{total_time:.2f}s | {completion_tokens} tokens | {tokens_per_sec:.1f} tok/s")

    results["last_output"] = text
    del pipe
    return results


def print_comparison(llama_results: dict, ov_results: dict):
    """Print side-by-side comparison."""
    print("\n" + "=" * 70)
    print("COMPARISON REPORT: OpenVINO vs llama.cpp on Gemma 3 1B (INT4)")
    print(f"Task: Text-to-JSON extraction | Runs: {NUM_RUNS} | Max tokens: {MAX_TOKENS}")
    print("=" * 70)

    for label, res in [("llama.cpp", llama_results), ("OpenVINO", ov_results)]:
        times = [r["total_time_s"] for r in res["runs"]]
        tps = [r["tokens_per_sec"] for r in res["runs"]]
        tokens = [r["completion_tokens"] for r in res["runs"]]

        print(f"\n--- {label} ---")
        print(f"  Model load time:      {res['load_time_s']:.2f}s")
        if len(times) > 1:
            print(f"  Avg generation time:  {statistics.mean(times):.2f}s (stdev {statistics.stdev(times):.2f}s)")
        else:
            print(f"  Avg generation time:  {statistics.mean(times):.2f}s")
        print(f"  Avg tokens/sec:       {statistics.mean(tps):.1f} tok/s")
        print(f"  Min tokens/sec:       {min(tps):.1f} tok/s")
        print(f"  Max tokens/sec:       {max(tps):.1f} tok/s")
        print(f"  Avg completion len:   {statistics.mean(tokens):.0f} tokens")
        print(f"  Median gen time:      {statistics.median(times):.2f}s")

    llama_avg_tps = statistics.mean([r["tokens_per_sec"] for r in llama_results["runs"]])
    ov_avg_tps = statistics.mean([r["tokens_per_sec"] for r in ov_results["runs"]])

    llama_med_time = statistics.median([r["total_time_s"] for r in llama_results["runs"]])
    ov_med_time = statistics.median([r["total_time_s"] for r in ov_results["runs"]])

    print("\n--- Head-to-Head ---")
    if ov_avg_tps > 0 and llama_avg_tps > 0:
        if ov_avg_tps > llama_avg_tps:
            print(f"  >> OpenVINO is {ov_avg_tps / llama_avg_tps:.2f}x FASTER in tokens/sec")
        else:
            print(f"  >> llama.cpp is {llama_avg_tps / ov_avg_tps:.2f}x FASTER in tokens/sec")

    print(f"  OpenVINO avg:  {ov_avg_tps:.1f} tok/s")
    print(f"  llama.cpp avg: {llama_avg_tps:.1f} tok/s")

    if ov_med_time > 0 and llama_med_time > 0:
        if ov_med_time < llama_med_time:
            print(f"  OpenVINO median latency {llama_med_time/ov_med_time:.2f}x lower")
        else:
            print(f"  llama.cpp median latency {ov_med_time/llama_med_time:.2f}x lower")

    # Output quality check
    print("\n--- Output Quality (last run) ---")
    for label, res in [("llama.cpp", llama_results), ("OpenVINO", ov_results)]:
        raw = res["last_output"].strip()
        # Try to extract JSON from the output (may be wrapped in ```json ... ```)
        text = raw
        if "```json" in text:
            text = text.split("```json", 1)[1]
        if "```" in text:
            text = text.split("```", 1)[0]
        text = text.strip()
        # Also try trimming to last complete } if first parse fails
        try:
            parsed = json.loads(text)
            print(f"  {label}: Valid JSON with {len(parsed)} keys")
        except json.JSONDecodeError:
            idx = text.rfind("}")
            if idx != -1:
                try:
                    parsed = json.loads(text[:idx+1])
                    print(f"  {label}: Valid JSON with {len(parsed)} keys (truncated, model degenerated after)")
                except json.JSONDecodeError as e2:
                    print(f"  {label}: Invalid JSON - {e2}")
                    print(f"    Raw output (first 500 chars): {raw[:500]}")
            else:
                print(f"  {label}: No JSON object found")
                print(f"    Raw output (first 500 chars): {raw[:500]}")

    print("\n" + "=" * 70)


def main():
    gguf_path = "/home/snape/projects/bench_inference_platforms/models/gemma-3-1b-it-gguf/gemma-3-1b-it-Q4_K_M.gguf"
    ov_dir = "/home/snape/projects/bench_inference_platforms/models/gemma-3-1b-it-ov-int4"

    if not os.path.exists(gguf_path):
        print(f"ERROR: GGUF model not found at {gguf_path}")
        sys.exit(1)
    if not os.path.isdir(ov_dir):
        print(f"ERROR: OpenVINO model not found at {ov_dir}")
        sys.exit(1)

    print(f"CPU: {os.popen('lscpu | grep \"Model name\"').read().strip()}")
    print(f"Cores: {os.cpu_count()}")
    print(f"Max new tokens: {MAX_TOKENS}")
    print(f"Runs per backend: {NUM_RUNS}")

    llama_results = benchmark_llamacpp(gguf_path)
    ov_results = benchmark_openvino(ov_dir)
    print_comparison(llama_results, ov_results)

    raw = {
        "llama_cpp": llama_results,
        "openvino": ov_results,
        "config": {
            "model": "gemma-3-1b-it",
            "quantization": "INT4 (Q4_K_M for GGUF, int4_asym group128 for OV)",
            "task": "text-to-json extraction",
            "source": "books.toscrape.com product page",
            "num_runs": NUM_RUNS,
            "max_tokens": MAX_TOKENS,
        }
    }
    results_path = "/home/snape/projects/bench_inference_platforms/results.json"
    with open(results_path, "w") as f:
        json.dump(raw, f, indent=2, default=str)
    print(f"\nRaw results saved to {results_path}")


if __name__ == "__main__":
    main()
