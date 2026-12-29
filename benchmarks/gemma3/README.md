# Gemma 3 Benchmarks

## Summary

Runs Gemma 3 under vAi and llama.cpp on the same GPU and compares prefill / decode throughput.

- Checkpoint: the same for both; llama.cpp reads the [f16 GGUF](#model-preparation) converted from it.
- Conditions, and where the frameworks differ: [benchmarks/README.md](../README.md#llm-benchmarks). Their command submission differs, which may affect decode.

## Model preparation

- vAi reads `data/tokenizers/gemma3/tokenizer.json` and `data/ckpts/gemma3/google/<size>/*.safetensors` (two shards for 4B), from the size's repository listed in [google-weights.h](../../models/production/gemma3/google-weights.h).
- llama.cpp reads `data/benchmarks/gemma3/<size>/model.gguf`, converted from the checkpoint as in [SETUP.md](../SETUP.md#llamacpp). The converter also needs `tokenizer.json`, copied from `data/tokenizers/gemma3/`, and the repository's `config.json`, `tokenizer.model`, `tokenizer_config.json`, `special_tokens_map.json` and `added_tokens.json` in the checkpoint folder.

## Building and running

Build as in [benchmarks/README.md](../README.md#building-and-running), then:

```bash
build/bin/bench-gemma3-vai
build/bin/bench-gemma3-llamacpp
```

*With no arguments a bench measures every prompt length in the tables below (128 256 512 1024 2048); pass lengths to measure only those (e.g. `bench-gemma3-vai 2048`).*

Options:

- `--size <name>`: which checkpoint to measure. The name is the folder under `data/ckpts/gemma3/google/` and `data/benchmarks/gemma3/`: `1B` (default) · `270M` · `4B`. Pass the same name to both benches.

  4B runs as text only: vAi loads its vision weights but never runs them, and llama.cpp's converter writes the language model alone, so the results do not measure image input.

  ```bash
  build/bin/bench-gemma3-vai      --size 270M
  build/bin/bench-gemma3-llamacpp --size 270M
  ```

- `--showText`: print rep 0's generated text for the last length after the table (off by default, so the output stays just the table)
- `BENCH_VERBOSE=1` (environment, llama.cpp bench): show llama.cpp's own logs

## Results

Each cell is the mean ± SD the bench prints, rounded; the Vulkan driver is its name and version from `vulkaninfo --summary` (in `vulkan-tools` or the Vulkan SDK).

### Gemma 3 1B

#### NVIDIA GeForce RTX 5090 (vast.ai)

| OS | Vulkan driver | GPU clock (core / memory) | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.99.02 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 19,585 ± 1,480 | 409.7 ± 31.6 |
|  | llama.cpp | 13,328 ± 1,051 | 341.0 ± 1.9 |
| 256 | vAi | 34,593 ± 65 | 390.8 ± 22.6 |
|  | llama.cpp | 21,375 ± 1,626 | 337.9 ± 1.2 |
| 512 | vAi | 51,245 ± 206 | 370.9 ± 23.9 |
|  | llama.cpp | 34,023 ± 104 | 336.4 ± 2.2 |
| 1024 | vAi | 72,716 ± 244 | 375.1 ± 38.2 |
|  | llama.cpp | 40,941 ± 2,853 | 334.2 ± 2.6 |
| 2048 | vAi | 88,827 ± 118 | 412.8 ± 32.8 |
|  | llama.cpp | 42,539 ± 310 | 332.2 ± 1.7 |

The bench warned of a large SD for vAi's decode at 1024.

#### NVIDIA GeForce RTX 4090 (vast.ai)

| OS | Vulkan driver | GPU clock (core / memory) | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.112.13 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 21,318 ± 1,722 | 334.6 ± 2.4 |
|  | llama.cpp | 14,180 ± 990 | 282.4 ± 2.3 |
| 256 | vAi | 35,263 ± 5,026 | 333.8 ± 1.7 |
|  | llama.cpp | 23,447 ± 1,722 | 275.6 ± 6.7 |
| 512 | vAi | 54,897 ± 331 | 331.9 ± 2.5 |
|  | llama.cpp | 33,036 ± 196 | 270.6 ± 3.7 |
| 1024 | vAi | 67,120 ± 304 | 329.9 ± 5.9 |
|  | llama.cpp | 38,495 ± 1,913 | 256.3 ± 17.0 |
| 2048 | vAi | 74,651 ± 255 | 332.2 ± 0.5 |
|  | llama.cpp | 35,697 ± 589 | 257.1 ± 3.7 |

The bench warned of a large SD for vAi's prefill at 256.

### Gemma 3 4B (text)

#### NVIDIA GeForce RTX 5090 (vast.ai)

| OS | Vulkan driver | GPU clock (core / memory) | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.99.02 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 9,451 ± 9 | 162.4 ± 0.2 |
|  | llama.cpp | 7,968 ± 503 | 142.4 ± 0.1 |
| 256 | vAi | 14,849 ± 76 | 163.2 ± 0.5 |
|  | llama.cpp | 13,349 ± 499 | 141.5 ± 0.2 |
| 512 | vAi | 20,058 ± 942 | 162.4 ± 0.9 |
|  | llama.cpp | 18,712 ± 43 | 138.2 ± 1.7 |
| 1024 | vAi | 22,294 ± 31 | 160.5 ± 0.5 |
|  | llama.cpp | 19,438 ± 140 | 136.6 ± 0.1 |
| 2048 | vAi | 23,681 ± 446 | 159.6 ± 0.2 |
|  | llama.cpp | 22,241 ± 97 | 136.0 ± 1.9 |

#### NVIDIA GeForce RTX 4090 (vast.ai)

| OS | Vulkan driver | GPU clock (core / memory) | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.112.13 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 7,548 ± 157 | 107.3 ± 0.1 |
|  | llama.cpp | 6,782 ± 405 | 100.1 ± 0.5 |
| 256 | vAi | 12,246 ± 225 | 107.3 ± 0.1 |
|  | llama.cpp | 10,569 ± 21 | 98.6 ± 0.5 |
| 512 | vAi | 15,428 ± 63 | 107.0 ± 0.1 |
|  | llama.cpp | 13,896 ± 601 | 98.3 ± 0.3 |
| 1024 | vAi | 17,523 ± 75 | 105.7 ± 0.5 |
|  | llama.cpp | 17,655 ± 22 | 96.6 ± 0.6 |
| 2048 | vAi | 17,612 ± 113 | 105.7 ± 0.5 |
|  | llama.cpp | 17,736 ± 259 | 96.1 ± 0.2 |
