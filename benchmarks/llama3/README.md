# Llama 3 Benchmarks

## Summary

Runs Llama 3 under vAi and llama.cpp on the same GPU and compares prefill / decode throughput.

- Checkpoint: the same for both; llama.cpp reads the [f16 GGUF](#model-preparation) converted from it.
- Conditions, and where the frameworks differ: [benchmarks/README.md](../README.md#llm-benchmarks). Their command submission differs, which may affect decode.
- Results measured so far: [Results](#results).

## Model preparation

- vAi reads `data/tokenizers/llama3/tokenizer.json` and `data/ckpts/llama3/meta/<size>/*.safetensors` (two shards for 3.2-3B), from the size's repository listed in [meta-weights.h](../../models/production/llama3/meta-weights.h).
- llama.cpp reads `data/benchmarks/llama3/<size>/model.gguf`, converted from the checkpoint as in [SETUP.md](../SETUP.md#llamacpp). The converter also needs `tokenizer.json`, copied from `data/tokenizers/llama3/`, and the repository's `config.json`, `tokenizer_config.json` and `special_tokens_map.json` in the checkpoint folder.

## Building and running

Build as in [benchmarks/README.md](../README.md#building-and-running), then:

```bash
build/bin/bench-llama3-vai
build/bin/bench-llama3-llamacpp
```

*With no arguments a bench measures every prompt length in the tables below (128 256 512 1024 2048); pass lengths to measure only those (e.g. `bench-llama3-vai 2048`).*

Options:

- `--size <name>`: which checkpoint to measure. The name is the folder under `data/ckpts/llama3/meta/` and `data/benchmarks/llama3/`: `3.2-1B` (default) or `3.2-3B`. Pass the same name to both benches.

  ```bash
  build/bin/bench-llama3-vai      --size 3.2-3B
  build/bin/bench-llama3-llamacpp --size 3.2-3B
  ```

- `--showText`: print rep 0's generated text for the last length after the table (off by default, so the output stays just the table)
- `BENCH_VERBOSE=1` (environment, llama.cpp bench): show llama.cpp's own logs

## Results

Each cell is the mean ± SD the bench prints, rounded; the Vulkan driver is its name and version from `vulkaninfo --summary` (in `vulkan-tools` or the Vulkan SDK).

### Llama 3.2-1B

#### NVIDIA GeForce RTX 5090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.99.02 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 26,753 ± 135 | 454.7 ± 32.0 |
|  | llama.cpp | 20,734 ± 1,894 | 408.8 ± 2.1 |
| 256 | vAi | 44,361 ± 151 | 438.9 ± 15.3 |
|  | llama.cpp | 34,519 ± 4,310 | 407.1 ± 3.1 |
| 512 | vAi | 61,703 ± 102 | 457.6 ± 22.9 |
|  | llama.cpp | 49,290 ± 5,027 | 406.5 ± 1.8 |
| 1024 | vAi | 74,599 ± 196 | 435.1 ± 25.3 |
|  | llama.cpp | 60,809 ± 102 | 404.7 ± 1.2 |
| 2048 | vAi | 80,337 ± 524 | 401.1 ± 7.8 |
|  | llama.cpp | 53,988 ± 3,798 | 394.8 ± 10.7 |

The bench warned of a large SD for llama.cpp's prefill at 256 and 512.

#### NVIDIA GeForce RTX 4090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.112.13 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 22,744 ± 1,310 | 317.9 ± 0.8 |
|  | llama.cpp | 18,506 ± 258 | 291.0 ± 1.1 |
| 256 | vAi | 44,724 ± 375 | 317.8 ± 0.6 |
|  | llama.cpp | 31,534 ± 3,482 | 289.0 ± 1.5 |
| 512 | vAi | 54,629 ± 487 | 316.5 ± 1.6 |
|  | llama.cpp | 48,944 ± 505 | 287.9 ± 1.0 |
| 1024 | vAi | 68,241 ± 96 | 314.3 ± 1.3 |
|  | llama.cpp | 56,487 ± 266 | 286.3 ± 2.1 |
| 2048 | vAi | 67,637 ± 807 | 306.3 ± 1.1 |
|  | llama.cpp | 54,856 ± 219 | 282.7 ± 1.9 |

The bench warned of a large SD for llama.cpp's prefill at 256.

#### Intel Panther Lake (Arc B390, Xe3)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 26.04.1 LTS | ANV, Mesa 26.3.0<sup>*</sup> | 2500 MHz | `c2aff25` | v0.8.0 |

<sup>*</sup> An in-house development build of Mesa, run with `ANV_CMAT_BLOCK2D=1` and `ANV_SPLIT_BARRIER=1`.

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 4,116 ± 17 | 40.92 ± 0.06 |
|  | llama.cpp | 2,653 ± 5 | 43.57 ± 0.06 |
| 256 | vAi | 6,789 ± 65 | 40.78 ± 0.11 |
|  | llama.cpp | 3,557 ± 10 | 43.17 ± 0.17 |
| 512 | vAi | 9,022 ± 36 | 40.77 ± 0.11 |
|  | llama.cpp | 3,565 ± 5 | 43.05 ± 0.06 |
| 1024 | vAi | 7,933 ± 15 | 40.52 ± 0.13 |
|  | llama.cpp | 3,254 ± 20 | 42.46 ± 0.20 |
| 2048 | vAi | 6,410 ± 8 | 39.95 ± 0.10 |
|  | llama.cpp | 2,437 ± 8 | 41.91 ± 0.14 |

#### AMD Strix Halo (Radeon 8060S, gfx1151)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.4 LTS | RADV, Mesa 26.3.3 | 2900 MHz | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 5,797 ± 40 | 85.96 ± 0.72 |
|  | llama.cpp | 1,753 ± 32 | 68.16 ± 0.70 |
| 256 | vAi | 8,694 ± 166 | 86.83 ± 1.37 |
|  | llama.cpp | 2,614 ± 123 | 68.42 ± 0.40 |
| 512 | vAi | 11,175 ± 75 | 86.59 ± 0.92 |
|  | llama.cpp | 3,524 ± 53 | 67.29 ± 0.64 |
| 1024 | vAi | 10,061 ± 223 | 85.07 ± 1.24 |
|  | llama.cpp | 3,829 ± 56 | 68.01 ± 0.55 |
| 2048 | vAi | 9,544 ± 25 | 84.72 ± 0.94 |
|  | llama.cpp | 4,169 ± 35 | 67.48 ± 0.35 |

#### AMD Strix Point (Radeon 890M, gfx1150)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 26.04.1 LTS | RADV, Mesa 26.3.3 | 2900 MHz | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 1,549 ± 8 | 16.73 ± 0.02 |
|  | llama.cpp | 1,051 ± 15 | 15.00 ± 1.26 |
| 256 | vAi | 1,613 ± 11 | 16.68 ± 0.02 |
|  | llama.cpp | 1,424 ± 30 | 13.50 ± 0.11 |
| 512 | vAi | 2,043 ± 18 | 15.59 ± 0.27 |
|  | llama.cpp | 1,571 ± 12 | 13.42 ± 0.10 |
| 1024 | vAi | 2,258 ± 7 | 15.51 ± 0.29 |
|  | llama.cpp | 1,567 ± 4 | 13.46 ± 0.15 |
| 2048 | vAi | 2,278 ± 10 | 15.63 ± 0.33 |
|  | llama.cpp | 1,547 ± 9 | 13.49 ± 0.31 |

### Llama 3.2-3B

#### NVIDIA GeForce RTX 5090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.99.02 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 12,185 ± 31 | 184.5 ± 4.4 |
|  | llama.cpp | 10,947 ± 292 | 194.2 ± 0.4 |
| 256 | vAi | 19,177 ± 26 | 181.9 ± 6.6 |
|  | llama.cpp | 17,420 ± 1,067 | 193.3 ± 0.2 |
| 512 | vAi | 24,046 ± 63 | 176.7 ± 10.3 |
|  | llama.cpp | 23,756 ± 732 | 192.1 ± 0.6 |
| 1024 | vAi | 28,021 ± 675 | 173.3 ± 6.2 |
|  | llama.cpp | 25,672 ± 62 | 186.5 ± 4.7 |
| 2048 | vAi | 27,910 ± 566 | 180.4 ± 9.8 |
|  | llama.cpp | 22,764 ± 37 | 176.6 ± 0.8 |

#### NVIDIA GeForce RTX 4090 (vast.ai)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.5 LTS | NVIDIA 595.112.13 | Unavailable | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 9,755 ± 23 | 130.1 ± 0.2 |
|  | llama.cpp | 8,870 ± 668 | 126.7 ± 0.4 |
| 256 | vAi | 18,797 ± 108 | 129.7 ± 0.1 |
|  | llama.cpp | 14,711 ± 805 | 127.6 ± 0.3 |
| 512 | vAi | 20,463 ± 121 | 128.5 ± 0.7 |
|  | llama.cpp | 21,156 ± 135 | 126.3 ± 0.7 |
| 1024 | vAi | 22,194 ± 598 | 128.4 ± 0.1 |
|  | llama.cpp | 23,686 ± 141 | 123.1 ± 1.4 |
| 2048 | vAi | 22,843 ± 108 | 126.4 ± 0.1 |
|  | llama.cpp | 23,214 ± 72 | 122.2 ± 0.2 |

#### Intel Panther Lake (Arc B390, Xe3)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 26.04.1 LTS | ANV, Mesa 26.3.0<sup>*</sup> | 2500 MHz | `c2aff25` | v0.8.0 |

<sup>*</sup> An in-house development build of Mesa, run with `ANV_CMAT_BLOCK2D=1` and `ANV_SPLIT_BARRIER=1`.

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 1,673 ± 14 | 16.66 ± 0.02 |
|  | llama.cpp | 1,192 ± 2 | 17.00 ± 0.05 |
| 256 | vAi | 2,782 ± 33 | 16.62 ± 0.02 |
|  | llama.cpp | 1,559 ± 5 | 16.89 ± 0.04 |
| 512 | vAi | 3,739 ± 25 | 16.55 ± 0.03 |
|  | llama.cpp | 1,619 ± 2 | 16.79 ± 0.03 |
| 1024 | vAi | 3,255 ± 3 | 16.39 ± 0.02 |
|  | llama.cpp | 1,502 ± 7 | 16.61 ± 0.02 |
| 2048 | vAi | 2,518 ± 6 | 16.11 ± 0.04 |
|  | llama.cpp | 1,233 ± 1 | 16.32 ± 0.02 |

#### AMD Strix Halo (Radeon 8060S, gfx1151)

| OS | Vulkan driver | GPU clock | vAi | llama.cpp |
|---|---|---|---|---|
| Ubuntu 24.04.4 LTS | RADV, Mesa 26.3.3 | 2900 MHz | `c2aff25` | v0.8.0 |

| prompt | framework | prefill (t/s) | decode (t/s) |
|---:|---|---:|---:|
| 128 | vAi | 2,214 ± 19 | 34.59 ± 0.16 |
|  | llama.cpp | 1,036 ± 10 | 33.27 ± 0.05 |
| 256 | vAi | 2,966 ± 11 | 34.66 ± 0.18 |
|  | llama.cpp | 1,406 ± 42 | 33.20 ± 0.04 |
| 512 | vAi | 3,509 ± 55 | 34.39 ± 0.04 |
|  | llama.cpp | 1,423 ± 23 | 33.13 ± 0.12 |
| 1024 | vAi | 3,574 ± 9 | 34.07 ± 0.12 |
|  | llama.cpp | 1,722 ± 18 | 32.86 ± 0.06 |
| 2048 | vAi | 3,364 ± 5 | 33.46 ± 0.06 |
|  | llama.cpp | 1,903 ± 4 | 32.21 ± 0.03 |
