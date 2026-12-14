# Whisper

Whisper(Radford et al., 2022)는 OpenAI에서 개발한 음성 인식용 인코더-디코더 트랜스포머입니다. 30초 길이의 log-mel 스펙트로그램이 convolution 두 개와 양방향 인코더를 거칩니다. 이어서 causal 디코더가 인코더 상태에 cross-attention을 하면서 텍스트 토큰을 예측합니다.

**참고자료**: [논문](https://arxiv.org/abs/2212.04356), [체크포인트(HuggingFace)](https://huggingface.co/openai/whisper-tiny), [저장소](https://github.com/openai/whisper)

## 크기

| 변형 | 팩토리 | `embedDim` | 인코더 / 디코더 레이어 | `numMels` |
|---|---|---|---|---|
| `tiny` | `ModelConfig::tiny()` | 384 | 4 / 4 | 80 |
| `base` | `ModelConfig::base()` | 512 | 6 / 6 | 80 |
| `small` | `ModelConfig::small()` | 768 | 12 / 12 | 80 |
| `medium` | `ModelConfig::medium()` | 1024 | 24 / 24 | 80 |
| `large-v3` | `ModelConfig::largeV3()` | 1280 | 32 / 32 | 128 |
| `large-v3-turbo` | `ModelConfig::largeV3Turbo()` | 1280 | 32 / 4 | 128 |

모든 크기의 헤드 차원은 64이고, 오디오 컨텍스트는 1,500개 위치, 텍스트 컨텍스트는 448개 위치입니다. `ModelConfig::byName("base")`는 변형 이름으로 크기를 고릅니다.

## 빌드 및 실행

가중치와 토크나이저는 `data/` 아래에 둡니다.

```bash
for v in tiny base; do
  mkdir -p data/ckpts/whisper/openai/$v data/tokenizers/whisper/$v
  curl -fL -o data/ckpts/whisper/openai/$v/model.safetensors https://huggingface.co/openai/whisper-$v/resolve/main/model.safetensors
  curl -fL -o data/tokenizers/whisper/$v/tokenizer.json https://huggingface.co/openai/whisper-$v/resolve/main/tokenizer.json
done
```

그다음 데모를 빌드하고 실행합니다.

```bash
cmake -S . -B build
cmake --build build --target demo-whisper --config Release
./build/bin/demo-whisper                          # tiny on data/audio/jfk.wav
./build/bin/demo-whisper your.wav base           # any 16-bit PCM or 32-bit float WAV
```

함께 들어 있는 `data/audio/jfk.wav`는 다음과 같이 전사됩니다.

> And so my fellow Americans ask not what your country can do for you ask what you can do for your country.

## 그래프

`whisper::Net`은 `group::Encoder`와 `group::Decoder` 두 그룹으로 만든 `NeuralNet` 하나입니다. 인코더는 30초 구간마다 한 번, 디코더는 토큰마다 한 번 실행됩니다. 호출마다 한쪽의 입력만 넣으므로 그쪽만 실행됩니다. 인코더의 cross K / V는 출력으로 나온 뒤 디코더의 입력으로 다시 들어가므로 GPU에 그대로 남습니다.

- **인코더**: `Conv1d(k=3, pad=1)`는 `[numMels, 1, 3000]` 이미지에 대한 2D `Convolution`으로 실행합니다. 로더는 각 1D 가중치를 3x3 가중치의 가운데 행에 놓고 나머지 행은 0으로 채웁니다. 블록은 `vai::group::Transformer<Classic, Separate>`이고, 값이 모두 0인 causal 마스크를 써서 양방향으로 동작합니다. 각 디코더 레이어의 cross K / V 프로젝션은 인코더 출력으로 계산합니다.
- **디코더**: 각 레이어는 KV 캐시를 쓰는 causal self-attention, 인코더의 K / V에 대한 cross-attention, MLP 순으로 이어집니다. cross-attention은 KV 캐시와 causal 마스크가 없는 `vai::node::Attention`입니다. K / V의 길이는 인코더 길이(1500)이고 모든 query가 그 전체를 참조합니다.
- **누적**: `Linear`는 기본적으로 FP32로 누적합니다. Whisper는 활성값의 이상치 때문에 FP16으로 합산하면 정확도가 떨어지지만, 기본값이 FP32이므로 따로 설정하지 않아도 됩니다.

## 제한 사항

- 오디오를 고정된 30초 구간으로 자르므로 경계에 걸친 단어가 나뉠 수 있습니다.
- 디코딩은 greedy 방식이며 타임스탬프, 토큰 억제, temperature fallback이 없습니다. 반복되거나 무음인 오디오에서는 224토큰 상한까지 같은 텍스트가 반복될 수 있습니다.
