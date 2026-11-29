# LFM2.5-VL Benchmarks

## Summary

Runs LFM2.5-VL under vAi and llama.cpp on the same GPU and compares prefill / decode throughput.

- Checkpoint: the same for both; llama.cpp reads the [f16 GGUFs](#model-preparation) of the language model and of the vision projector (`mmproj`) converted from it.
- Workload: one seeded random 512 x 512 image (`common/lfm2vl-inputs.h`), a single tile, so the prompt holds 256 image tokens, then the first N tokens of the paragraph in `common/bench-inputs.h`. Prefill covers the vision tower, the projector and the decoder.
- Conditions, and where the frameworks differ: [benchmarks/README.md](../README.md#llm-benchmarks). Their command submission differs, which may affect decode.

## Model preparation

Begin once the LFM2.5-VL checkpoint (`data/tokenizers/lfm2vl/<size>/tokenizer.json` + `data/ckpts/lfm2vl/liquid/<size>/model.safetensors`) is in place, taken from the size's repository listed in [liquid-weights.h](../../models/experimental/lfm2vl/liquid-weights.h). The vAi bench needs only these files.

The llama.cpp bench reads `data/benchmarks/lfm2vl/<size>/model.gguf` and `mmproj.gguf`, converted from the checkpoint as in [SETUP.md](../SETUP.md#llamacpp). The converter also needs these files in the checkpoint folder: the tokenizer, copied from where vAi keeps it, and the rest from the same repository:

```bash
cp data/tokenizers/lfm2vl/<size>/tokenizer.json data/ckpts/lfm2vl/liquid/<size>/
curl -fL -o data/ckpts/lfm2vl/liquid/<size>/config.json https://huggingface.co/<repository>/resolve/main/config.json
curl -fL -o data/ckpts/lfm2vl/liquid/<size>/generation_config.json https://huggingface.co/<repository>/resolve/main/generation_config.json
curl -fL -o data/ckpts/lfm2vl/liquid/<size>/processor_config.json https://huggingface.co/<repository>/resolve/main/processor_config.json
curl -fL -o data/ckpts/lfm2vl/liquid/<size>/tokenizer_config.json https://huggingface.co/<repository>/resolve/main/tokenizer_config.json
curl -fL -o data/ckpts/lfm2vl/liquid/<size>/chat_template.jinja https://huggingface.co/<repository>/resolve/main/chat_template.jinja
```

> [!WARNING]
> llama.cpp's converter fails on these repositories' `tokenizer_config.json`, written for transformers 5 (`"tokenizer_class": "TokenizersBackend"`, `extra_special_tokens` as a list), which its pinned transformers 4.57.6 cannot load. Rewrite it before converting; vAi does not read it.

```bash
.venv-llamacpp-convert/bin/python - data/ckpts/lfm2vl/liquid/<size>/tokenizer_config.json <<'EOF'
import json, sys
path = sys.argv[1]
cfg = json.load(open(path, encoding="utf-8"))
cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
for key in ("extra_special_tokens", "model_specific_special_tokens"):
    if isinstance(cfg.get(key), list):
        del cfg[key]
json.dump(cfg, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
EOF
```

`mmproj.gguf` comes from the same command as `model.gguf`, with `--mmproj`:

```bash
.venv-llamacpp-convert/bin/python $CONVERT/convert_hf_to_gguf.py data/ckpts/lfm2vl/liquid/<size> --outtype f16 --mmproj --outfile data/benchmarks/lfm2vl/<size>/mmproj.gguf
```

## Building and running

Build as in [benchmarks/README.md](../README.md#building-and-running), then:

```bash
build/bin/bench-lfm2vl-vai
build/bin/bench-lfm2vl-llamacpp
```

*With no arguments a bench measures every text length in the tables below (128 256 512 1024 2048); pass lengths to measure only those (e.g. `bench-lfm2vl-vai 512`).*

Options:

- `--size <name>`: which checkpoint to measure. The name is the folder under `data/ckpts/lfm2vl/liquid/` and `data/benchmarks/lfm2vl/`: `450M` (default) · `1.6B` · `3B`. Pass the same name to both benches.

  ```bash
  build/bin/bench-lfm2vl-vai      --size 1.6B
  build/bin/bench-lfm2vl-llamacpp --size 1.6B
  ```

- `--image <path>` (vAi bench): another input image; a large one is tiled, so its prompt holds more image tokens than the llama.cpp bench's
- `--showText`: print rep 0's generated text for the last length after the table (off by default, so the output stays just the table)
- `BENCH_VERBOSE=1` (environment, llama.cpp bench): show llama.cpp's own logs

## Results

Each cell is mean ± SD, as the bench prints it; the Vulkan driver is its name and version from `vulkaninfo --summary` (in `vulkan-tools` or the Vulkan SDK). For N = 128 · 256 · 512 · 1024 · 2048 text tokens the prompts hold 395 · 523 · 779 · 1291 · 2315 tokens in all.

### LFM2.5-VL 450M

#### {GPU name}

| OS | Vulkan driver | GPU clock (core / memory) | vAi |
|---|---|---|---|
| {OS} | {driver} | {core} / {memory} | {commit} |

| text | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | - | - |
|  | llama.cpp | - | - |
| 256 | vAi | - | - |
|  | llama.cpp | - | - |
| 512 | vAi | - | - |
|  | llama.cpp | - | - |
| 1024 | vAi | - | - |
|  | llama.cpp | - | - |
| 2048 | vAi | - | - |
|  | llama.cpp | - | - |

### LFM2.5-VL 1.6B

#### {GPU name}

| OS | Vulkan driver | GPU clock (core / memory) | vAi |
|---|---|---|---|
| {OS} | {driver} | {core} / {memory} | {commit} |

| text | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | - | - |
|  | llama.cpp | - | - |
| 256 | vAi | - | - |
|  | llama.cpp | - | - |
| 512 | vAi | - | - |
|  | llama.cpp | - | - |
| 1024 | vAi | - | - |
|  | llama.cpp | - | - |
| 2048 | vAi | - | - |
|  | llama.cpp | - | - |

### LFM2.5-VL 3B

#### {GPU name}

| OS | Vulkan driver | GPU clock (core / memory) | vAi |
|---|---|---|---|
| {OS} | {driver} | {core} / {memory} | {commit} |

| text | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | - | - |
|  | llama.cpp | - | - |
| 256 | vAi | - | - |
|  | llama.cpp | - | - |
| 512 | vAi | - | - |
|  | llama.cpp | - | - |
| 1024 | vAi | - | - |
|  | llama.cpp | - | - |
| 2048 | vAi | - | - |
|  | llama.cpp | - | - |
