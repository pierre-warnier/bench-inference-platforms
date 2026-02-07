"""Debug OpenVINO output to understand what's happening."""
import os
import openvino_genai as ov_genai

model_dir = "/home/snape/projects/bench_inference_platforms/models/gemma-3-1b-it-ov-int4"

pipe = ov_genai.LLMPipeline(model_dir, "CPU",
    INFERENCE_NUM_THREADS=os.cpu_count(),
    PERFORMANCE_HINT="LATENCY")

config = ov_genai.GenerationConfig()
config.max_new_tokens = 100
config.do_sample = False

# Test 1: Simple prompt (no template)
print("=== Test 1: Simple prompt ===")
out = pipe.generate("What is 2+2? Answer with just the number.", config)
print(f"Output: [{str(out)}]")
print(f"Type: {type(out)}")

# Test 2: Raw templated prompt (what we use in benchmark)
print("\n=== Test 2: Raw Gemma template ===")
raw_prompt = """<start_of_turn>user
Extract JSON from this: "iPhone 15, $999, Apple"
Return: {"product": ..., "price": ..., "brand": ...}
<end_of_turn>
<start_of_turn>model
```json
"""
out2 = pipe.generate(raw_prompt, config)
print(f"Output: [{str(out2)}]")

# Test 3: Check if stop_strings work
print("\n=== Test 3: With stop_strings ===")
config3 = ov_genai.GenerationConfig()
config3.max_new_tokens = 100
config3.do_sample = False
config3.stop_strings = {"```"}
out3 = pipe.generate("Write a short poem about cats.", config3)
print(f"Output: [{str(out3)}]")

# Test 4: Token counter debug
print("\n=== Test 4: Token counter ===")

class DebugStreamer(ov_genai.StreamerBase):
    def __init__(self):
        super().__init__()
        self.count = 0
    def put(self, token_id):
        self.count += 1
        if self.count <= 5:
            print(f"  Token #{self.count}: {token_id} (type={type(token_id)})")
        return False
    def end(self):
        print(f"  Total tokens streamed: {self.count}")

config4 = ov_genai.GenerationConfig()
config4.max_new_tokens = 20
config4.do_sample = False

streamer = DebugStreamer()
out4 = pipe.generate("Count from 1 to 10:", config4, streamer)
print(f"Output: [{str(out4)}]")
