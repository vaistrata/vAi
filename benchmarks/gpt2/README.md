# GPT-2 Benchmarks

## Summary

Runs GPT-2 under vAi and llama.cpp on the same GPU and compares prefill / decode throughput.

- Checkpoint: the same for both; llama.cpp reads the [f16 GGUF](#model-preparation) converted from it.
- Conditions, and where the frameworks differ: [benchmarks/README.md](../README.md#llm-benchmarks). Their command submission differs, which may affect decode.
- Results measured so far: [Results](#results).

> [!IMPORTANT]
> vAi holds GPT-2's linear biases and position embedding in FP16, where llama.cpp's GGUF keeps them in F32. Tested to cost no precision: in a PyTorch FP32 forward this moves the output about a thousandth as much as the F16 weights both frameworks share, and both pick the same top-1 token at every position checked.

## Model preparation

- vAi reads `data/tokenizers/gpt2/tokenizer.json` and `data/ckpts/gpt2/openai/<size>/model.safetensors`, from the size's repository listed in [openai-weights.h](../../models/production/gpt2/openai-weights.h).
- llama.cpp reads `data/benchmarks/gpt2/<size>/model.gguf`, converted from the checkpoint as in [SETUP.md](../SETUP.md#llamacpp). The converter also needs `tokenizer.json`, copied from `data/tokenizers/gpt2/`, and the repository's `config.json` in the checkpoint folder.

> [!WARNING]
> llama.cpp's converter fails on this checkpoint with `Can not map tensor 'h.0.attn.bias'`. Remove the `.attn.bias` tensors from `model.safetensors` before converting; vAi does not need them.

## Building and running

Build as in [benchmarks/README.md](../README.md#building-and-running), then:

```bash
build/bin/bench-gpt2-vai
build/bin/bench-gpt2-llamacpp
```

*With no arguments a bench measures every prompt length in the tables below (128 256 512); pass lengths to measure only those (e.g. `bench-gpt2-vai 512`).*

Options:

- `--size <name>`: which checkpoint to measure. The name is the folder under `data/ckpts/gpt2/openai/` and `data/benchmarks/gpt2/`: `124M` (default) · `355M` · `774M` · `1.5B`. Pass the same name to both benches.

  ```bash
  build/bin/bench-gpt2-vai      --size 355M
  build/bin/bench-gpt2-llamacpp --size 355M
  ```

- `--showText`: print rep 0's generated text for the last length after the table (off by default, so the output stays just the table)
- `BENCH_VERBOSE=1` (environment, llama.cpp bench): show llama.cpp's own logs

## Results

Each cell is the mean ± SD the bench prints, rounded; the Vulkan driver is its name and version from `vulkaninfo --summary` (in `vulkan-tools` or the Vulkan SDK).

### GPT-2 124M

#### NVIDIA GeForce RTX 5090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.99.02 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 88,732 ± 557 | 1,961 ± 40 |
|  | llama.cpp | 36,468 ± 113 | 862 ± 12 |
| 256 | vAi | 167,357 ± 545 | 1,965 ± 32 |
|  | llama.cpp | 60,501 ± 12,440 | 869 ± 7 |
| 512 | vAi | 273,838 ± 732 | 1,910 ± 45 |
|  | llama.cpp | 98,368 ± 13,444 | 860 ± 9 |

The bench warned of a large SD for llama.cpp's prefill at 256 and 512.

#### NVIDIA GeForce RTX 4090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.112.13 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 92,512 ± 339 | 1,690 ± 22 |
|  | llama.cpp | 42,242 ± 142 | 924 ± 14 |
| 256 | vAi | 144,704 ± 38,155 | 1,689 ± 24 |
|  | llama.cpp | 68,768 ± 16,109 | 927 ± 9 |
| 512 | vAi | 242,755 ± 8,763 | 1,647 ± 28 |
|  | llama.cpp | 109,100 ± 14,949 | 918 ± 12 |

The bench warned of a large SD for vAi's prefill at 256 and llama.cpp's prefill at 256 and 512.

#### Intel Panther Lake (Arc B390, Xe3)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 26.04.1 LTS | ANV, Mesa 26.3.0<sup>*</sup> | 2500 MHz | `c2aff25` | v0.8.0 |

<sup>*</sup> An in-house development build of Mesa, run with `ANV_CMAT_BLOCK2D=1` and `ANV_SPLIT_BARRIER=1`.

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 19,967 ± 680 | 315.8 ± 0.9 |
|  | llama.cpp | 11,247 ± 144 | 312.1 ± 0.5 |
| 256 | vAi | 31,207 ± 269 | 311.6 ± 0.7 |
|  | llama.cpp | 14,647 ± 91 | 298.9 ± 0.7 |
| 512 | vAi | 38,783 ± 696 | 300.1 ± 4.8 |
|  | llama.cpp | 16,442 ± 525 | 284.2 ± 0.4 |

#### AMD Strix Halo (Radeon 8060S, gfx1151)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.4 LTS | RADV, Mesa 26.3.3 | 2900 MHz | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 42,871 ± 1,272 | 684.5 ± 69.8 |
|  | llama.cpp | 21,936 ± 766 | 658.7 ± 2.1 |
| 256 | vAi | 60,289 ± 811 | 572.5 ± 13.7 |
|  | llama.cpp | 33,453 ± 144 | 662.2 ± 1.0 |
| 512 | vAi | 74,803 ± 1,715 | 526.1 ± 26.4 |
|  | llama.cpp | 41,815 ± 637 | 638.4 ± 4.9 |

The bench warned of a large SD for vAi's decode at 128.

#### AMD Strix Point (Radeon 890M, gfx1150)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 26.04.1 LTS | RADV, Mesa 26.3.3 | 2900 MHz | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 7,796 ± 102 | 141.7 ± 1.9 |
|  | llama.cpp | 6,469 ± 19 | 146.6 ± 2.4 |
| 256 | vAi | 9,716 ± 65 | 141.5 ± 0.2 |
|  | llama.cpp | 7,970 ± 15 | 140.0 ± 2.8 |
| 512 | vAi | 13,587 ± 63 | 134.3 ± 0.2 |
|  | llama.cpp | 9,338 ± 23 | 135.0 ± 1.1 |
