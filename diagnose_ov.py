"""Diagnose OpenVINO performance on Gemma 3 1B."""
import time
import os
import openvino as ov
import openvino_genai as ov_genai

model_dir = "/home/snape/projects/bench_inference_platforms/models/gemma-3-1b-it-ov-int4"

core = ov.Core()
print(f"OpenVINO version: {ov.__version__}")
print(f"Available devices: {core.available_devices}")
for device in core.available_devices:
    try:
        print(f"  {device}: {core.get_property(device, 'FULL_DEVICE_NAME')}")
    except Exception as e:
        print(f"  {device}: (error getting name: {e})")

prompt = "What is 2+2? Answer briefly:"

config = ov_genai.GenerationConfig()
config.max_new_tokens = 50
config.temperature = 0.0
config.do_sample = False

# Test each available device
for device in core.available_devices:
    print(f"\n{'='*50}")
    print(f"Testing device: {device}")
    print(f"{'='*50}")
    try:
        t0 = time.perf_counter()
        if device == "CPU":
            pipe = ov_genai.LLMPipeline(model_dir, device,
                INFERENCE_NUM_THREADS=os.cpu_count(),
                PERFORMANCE_HINT="LATENCY")
        else:
            pipe = ov_genai.LLMPipeline(model_dir, device)
        load_time = time.perf_counter() - t0
        print(f"  Loaded in {load_time:.2f}s")

        # Cold run
        t0 = time.perf_counter()
        out = pipe.generate(prompt, config)
        elapsed = time.perf_counter() - t0
        print(f"  Cold run: {elapsed:.2f}s")
        print(f"  Output: {str(out)[:150]}")

        # Warm run
        t0 = time.perf_counter()
        out = pipe.generate(prompt, config)
        elapsed = time.perf_counter() - t0
        print(f"  Warm run: {elapsed:.2f}s")

        # Estimate tok/s from warm run (50 max tokens)
        print(f"  ~{50/elapsed:.1f} tok/s (upper bound, 50 max tokens)")

        del pipe
    except Exception as e:
        print(f"  FAILED: {e}")
