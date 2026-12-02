# LFM2.5-VL

LFM2.5-VL(Liquid AI)은 비전-언어 모델입니다. SigLIP2 NaFlex 비전 타워가 이미지를 원래 종횡비에 가깝게 읽고,
pixel-unshuffle 프로젝터가 2 x 2 패치를 이미지 토큰 하나로 묶으며, LFM2 디코더가 이미지 토큰이 들어간 프롬프트로 텍스트를 생성합니다.
디코더는 하이브리드 구조로, 대부분의 블록이 어텐션 대신 게이트 short convolution을 쓰고 일부 블록만 GQA 어텐션을 유지합니다.

지원 크기는 450M, 1.6B, 3B입니다. 구현은 실험 단계입니다(`models/experimental/lfm2vl/`).

**참고**: 모델 카드와 체크포인트:
[450M](https://huggingface.co/LiquidAI/LFM2.5-VL-450M),
[1.6B](https://huggingface.co/LiquidAI/LFM2.5-VL-1.6B),
[3B](https://huggingface.co/LiquidAI/LFM2.5-VL-3B)

## 구성

```cpp
namespace lfm2vl = model::experimental::lfm2vl;

auto modelCfg = lfm2vl::ModelConfig::get("450M");

lfm2vl::Net net({
    .device        = device,
    .wDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .maxRuntimeContext = 4096,
});
```

### NeuralNetConfig

기본값을 사용합니다. 가중치는 `wDefaultDtype`(FP16), norm 계수는 FP32, 활성값은 `oDefaultDtype`(FP16)입니다.
자세한 내용은 [vAi 사용법 > NeuralNet](../03-usage/neural-net.md)을 참조하세요.

### ModelConfig

`ModelConfig::get(variant)`가 크기별 구성을 반환합니다. `variant`는 체크포인트 폴더 이름이기도 합니다.

| `variant` | 비전 타워 | 디코더 블록 (어텐션) | `embedDim` | `ffnHiddenDim` | 어휘 크기 | `imageTokenId` |
|---|---|---:|---:|---:|---:|---:|
| `450M` | SigLIP2 base/16 (12블록, 768) | 16 (6) | 1024 | 4608 | 65536 | 396 |
| `1.6B` | SigLIP2 So400m/16 (27블록, 1152) | 16 (6) | 2048 | 8192 | 65536 | 396 |
| `3B` | SigLIP2 So400m/16 (27블록, 1152) | 30 (8) | 2048 | 10752 | 128000 | 124907 |

`attentionBlocks`는 디코더의 어텐션 블록 위치(체크포인트 `config.json`의 `layer_types`)를 표시하며, 나머지 블록은 short convolution 블록입니다.
`processorCfg`는 `processor_config.json`을 따릅니다(3B는 bicubic, 나머지는 bilinear 리샘플).

### RuntimeConfig

| 필드 | 기본값 | 설명 |
|---|---|---|
| `kvCacheDtype` | `Fp16` | KV 캐시 dtype |
| `maxRuntimeContext` | `uint32_t(-1)` | KV 캐시 토큰 수, 학습 컨텍스트로 제한 |
| `prefillChunk` | `0` | forward 하나의 텍스트 토큰 수(0: 나누지 않음). 이미지 뷰의 forward는 나누지 않음 |

## vAi 그래프

vAi에서 모델은 노드를 `-`로 연결한 DAG입니다. 자세한 내용은 [vAi 사용법 > Node](../03-usage/node.md)와 [NodeGroup](../03-usage/node-group.md)을 참조하세요.

*`N`: 뷰 하나의 패치 수, `T`: forward 하나의 행 수(뷰의 이미지 토큰 뒤에 텍스트 토큰).*

### 모델 구조

```cpp
input("inPatches")  -            visionEncoder - "in0"/catTokens;   // [N, 768] -> [N / 4, D]
input("inPosition") - "position"/visionEncoder;                    // 그리드의 위치 임베딩 행
input("inTokenIds") -                embedding - "in1"/catTokens;   // [T_text] -> [T_text, D]
catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
```

이미지는 하나 이상의 뷰가 됩니다([`processing.h`](../../../models/experimental/lfm2vl/processing.h), 체크포인트를 저장한 transformers 5의 HF `Lfm2VlImageProcessor` 포팅).
이미지 전체를 변마다 32픽셀 배수로 리사이즈하거나, `maxImageTokens * maxPixelsTolerance`를 넘으면 512 x 512 타일과 썸네일로 나눕니다.
`prefill()`은 뷰마다 forward를 따로 실행하며, 뷰의 이미지 토큰을 프롬프트에서 그 뒤에 오는 텍스트 앞에 둡니다.
따라서 뷰는 HF의 padding mask처럼 자기 패치만 봅니다. `inPosition`은 16 x 16 위치 테이블을 뷰의 그리드 크기로 (antialias bilinear) 리사이즈한 값입니다.

### NodeGroup

#### VisionEncoder

SigLIP2 타워와 커넥터를 묶은 그룹으로, [`groups/vision-encoder.h`](../../../models/experimental/lfm2vl/groups/vision-encoder.h)에 있습니다.
`patchEmbed`는 `processing.h`가 잘라 둔 패치 행에 적용하는 `Linear`이며, 위치 임베딩 행을 residual(`position` 슬롯)로 받습니다.

```cpp
patchEmbed - encoder - connector;   // [N, 768] -> [N, Dv] -> [N, Dv] -> [N / 4, D]
```

#### Connector

```cpp
unshuffle - linear1 - linear2;   // [gh * gw, C] -> [(gh / 2) * (gw / 2), 4C] -> exact GELU -> [.., D]
```

#### ShortConvBlock

`TransformerBlock<Default>`의 틀에서 어텐션 자리에 `ShortConvMixer`를 둔 블록입니다.
mixer가 `[B | C | x]` 세 블록으로 투영하고, `node::ShortConv`가 `C * conv(B * x)`를 커널 하나로 계산합니다.

```cpp
input - norm1 -    mixer - lastRow - norm2 -    ffn;
input - "residual"/mixer - lastRow - "residual"/ffn;
```

#### Decoder

LFM2 스택입니다. `attentionBlocks` 비트가 켜진 자리는 어텐션 블록(QK norm, RoPE가 있는 `TransformerBlock<Default>`), 나머지는 `ShortConvBlock`이고, 그 뒤에 게이트와 최종 RMS norm이 옵니다.
토큰을 내지 않는 forward(이미지 앞의 텍스트, 나눈 prefill의 앞 조각)는 게이트를 닫아 norm과 LM head를 건너뜁니다.

### 모델 전용 노드

LFM2.5-VL에 필요한 연산입니다. 구현은 [`models/experimental/lfm2vl/nodes/`](../../../models/experimental/lfm2vl/nodes/)와
[`shaders/`](../../../models/experimental/lfm2vl/shaders/)에 있습니다.

| 노드 | 설명 | 커널 |
|---|---|---|
| `node::ShortConv` | LFM2 게이트 depthwise causal convolution. 마지막 `L - 1`행을 forward 사이에 이어 가며, KV 캐시 카운터로 초기화 | `short-conv.comp` |
| `node::PixelUnshuffle` | 패치 그리드의 space-to-depth, 그리드는 뷰마다 설정 | `pixel-unshuffle.comp` |

### 사용 노드

[`Linear`](../06-nodes.md#linear),
[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`Concat`](../06-nodes.md#concat),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`LayerNorm`](../06-nodes.md#layernorm),
[`Attention`](../06-nodes.md#attention),
[`Gate`](../06-nodes.md#gate),
[`TopKSampling`](../06-nodes.md#topksampling)

## 체크포인트

체크포인트는 `data/ckpts/lfm2vl/liquid/` 아래 사이즈별 폴더(`ModelConfig::variant`)에, 토크나이저는 `data/tokenizers/lfm2vl/` 아래 같은 이름의 폴더에 둡니다.
`tokenizer.json`은 크기마다 다르므로(3B는 어휘가 다름) 크기별로 받습니다. 데모 입력 이미지는 `data/images/`에 있습니다.

```
data/
├── ckpts/lfm2vl/liquid/
│   ├── 450M/
│   │   └── model.safetensors
│   ├── 1.6B/
│   │   └── model.safetensors
│   └── 3B/
│       └── model.safetensors
├── tokenizers/lfm2vl/
│   ├── 450M/
│   │   └── tokenizer.json
│   └── ...
└── images/
    └── dog.jpg                   데모 입력
```

크기별 저장소(`LiquidAI/LFM2.5-VL-<크기>`)에서 받아 별도 변환 없이 그대로 씁니다(bf16). 가중치는 [LFM Open License v1.0](https://huggingface.co/LiquidAI/LFM2.5-VL-450M/blob/main/LICENSE)을 따릅니다.

```bash
mkdir -p data/ckpts/lfm2vl/liquid/450M data/tokenizers/lfm2vl/450M
curl -L -o data/tokenizers/lfm2vl/450M/tokenizer.json https://huggingface.co/LiquidAI/LFM2.5-VL-450M/resolve/main/tokenizer.json
curl -L -o data/ckpts/lfm2vl/liquid/450M/model.safetensors \
  https://huggingface.co/LiquidAI/LFM2.5-VL-450M/resolve/main/model.safetensors
```

HuggingFace 저장소의 **Files and versions** 탭에서 `model.safetensors`와 `tokenizer.json`을 직접 내려받거나 위 명령으로 받으면 됩니다.

### 가중치 로드

```cpp
#include "net.h"
#include "liquid-weights.h"

loadWeights<"liquid">(net);   // data/ckpts/lfm2vl/liquid/<variant>/
```

## 실행

### 빌드와 실행

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target demo-lfm2vl
./build/bin/demo-lfm2vl
# Windows (Visual Studio): build\bin\Release\demo-lfm2vl.exe
```

### demo-lfm2vl

450M으로 `data/images/dog.jpg`를 설명하고, prefill / decode 시간과 노드별 GPU 프로파일을 출력합니다.
