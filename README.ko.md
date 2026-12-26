<div align="center">

<img src="assets/icon.svg" alt="MoE-Turbo Icon" width="108" height="108" />

<h1>MoE-Turbo</h1>

<p><strong>35B급 희소 MoE 모델을 8 GB VRAM 노트북에 담고도, 바람처럼 빠르게.</strong></p>

<p>
  Windows 로컬 고성능 MoE 추론 엔진 · 1M 풀 컨텍스트 · 3사 네이티브 API · 깔끔한 버티컬 슬라이스 아키텍처
</p>

<p>
  <img src="https://img.shields.io/badge/Windows-10%20%2F%2011%20x64-0F0F0F?style=flat-square&logo=windows&logoColor=E6E6E2&labelColor=404040" alt="Windows 10/11 x64" />
  <img src="https://img.shields.io/badge/VRAM-8GB%20Ready-E6E6E2?style=flat-square&logo=nvidia&logoColor=E6E6E2&labelColor=0F0F0F" alt="8GB VRAM Ready" />
  <img src="https://img.shields.io/badge/Peak%20Decode-186.67%20tok%2Fs-E6E6E2?style=flat-square&labelColor=0F0F0F" alt="Peak Decode 186.67 tok/s" />
  <img src="https://img.shields.io/badge/Prefill-3%2C000%2B%20tok%2Fs-8C8C8A?style=flat-square&labelColor=0F0F0F" alt="Prefill 3,000+ tok/s" />
  <img src="https://img.shields.io/badge/Context-1M%20(1%2C048%2C576)-404040?style=flat-square&labelColor=0F0F0F" alt="1M Context" />
  <img src="https://img.shields.io/badge/API-OpenAI%20%C2%B7%20Anthropic%20%C2%B7%20Gemini-8C8C8A?style=flat-square&labelColor=404040" alt="OpenAI Anthropic Gemini API" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-E6E6E2?style=flat-square&logo=python&logoColor=E6E6E2&labelColor=404040" alt="Python 3.11+" />
</p>

<p>
  <a href="README.md">English</a>
  &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a>
  &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a>
  &nbsp;·&nbsp;
  <strong>한국어</strong>
</p>

<p>
  <a href="#왜-moe-turbo인가"><strong>핵심 장점</strong></a>
  &nbsp;·&nbsp;
  <a href="#깔끔한-코드-원하는-곳만-고치기"><strong>디렉터리와 커스터마이징</strong></a>
  &nbsp;·&nbsp;
  <a href="#몇-분-만에-실행하기"><strong>빠른 시작</strong></a>
  &nbsp;·&nbsp;
  <a href="#한-줄-python으로-바로-호출"><strong>Python API</strong></a>
  &nbsp;·&nbsp;
  <a href="#3사-네이티브-api와-읽기-전용-모니터"><strong>API·모니터</strong></a>
  &nbsp;·&nbsp;
  <a href="#문서-더-보기"><strong>문서</strong></a>
</p>

</div>

---

## 왜 MoE-Turbo인가?

평범한 Windows 노트북에서 35B 모델을 돌리려면 예전엔 선택지가 둘뿐이었습니다. VRAM이 터져 실행조차 안 되거나, 너무 느려서 창을 닫아버리거나.

**MoE-Turbo**는 그 한계를 정면으로 깨뜨립니다. 자주 쓰는 핫 전문가는 GPU VRAM에 고정하고, 콜드 전문가와 계층형 KV는 호스트 RAM과 NVMe로 분산합니다. 여기에 프리페치, DFlash2 블록 투기 검증, Windows 네이티브 스케줄링을 묶어 **4090도, 클라우드 GPU도 없이, 컨텍스트를 잘라내지 않고** 그대로 돌립니다.

초기 버전은 Qwen4-35B-A3B 같은 희소 MoE 아키텍처와 커뮤니티 빌드로 출발했지만, 코드베이스 자체는 오래 확장하고 자유롭게 손볼 수 있게 설계했습니다.

| | 장점 | 바로 체감되는 부분 |
| :-: | :--- | :--- |
| ⚡ | **최고 186.67 tok/s Decode** | 8 GB VRAM 노트북에서도 시원하게 흘러나오는 스트리밍 속도 (기존 최고 180 안팎에서 발열·환경이 맞으면 **186+** 도달) |
| 💨 | **3,000+ tok/s 콜드 Prefill** | 16K급 코드베이스, 긴 문서, 깊은 대화도 던져 넣자마자 바로 생성 시작 |
| ♾️ | **1,048,576 풀 컨텍스트** | 모든 위치를 그대로 유지. **절단 없음, 요약 대체 없음**. VRAM / 고정 RAM / NVMe 3계층 KV가 뒷받침 |
| 🎯 | **99%+ Agent 프리픽스 캐시 적중** | 여러 턴의 코딩, 도구 호출, 리포지토리 수정에서도 긴 기록을 거의 즉시 이어받음 |
| 👁️ | **멀티모달 및 전체 기능 지원** | 텍스트·이미지·비디오·추론 강도·도구 호출을 기본으로 모두 제공 |
| 🛡️ | **진짜 라우팅, 꼼수 없음** | 프리페치는 데이터 미리 옮기기, 드래프트는 미리 짚어보기만 수행. 최종 라우팅과 모든 토큰 확정은 언제나 타깃 모델이 결정 |
| ⇄ | **OpenAI / Anthropic / Gemini 지원** | 3사 네이티브 스트리밍 인터페이스를 로컬에서 바로 제공. 기존 클라이언트 그대로 연결 |
| 📂 | **깔끔한 코드, 원하는 곳만 고치기** | 기능별 버티컬 슬라이스와 교체 가능한 실행 포트. 정책 하나 바꿀 때 저장소 전체를 뒤질 필요 없음 |

> 실제 속도는 드라이버, 발열, 전원 모드, 백그라운드 부하에 따라 달라집니다. 같은 노트북이라도 컨디션에 따라 체감이 다를 수 있습니다.

---

## 깔끔한 코드, 원하는 곳만 고치기

속도만큼이나 중요하게 잡은 기준은 **정돈된 구조와 선명한 경계**입니다. 저장소를 열면 어디를 손봐야 할지 한눈에 보입니다.

모든 모듈은 기능과 추론 단계별로 버티컬 슬라이스 구성입니다. 프로토콜 계층은 엔진 내부를 모르고, 정책 계층은 HTTP나 모니터를 모릅니다. 실제 구현 연결은 `windows/launch/composition.py` 단 한 곳에서만 이뤄집니다.

```text
MoE-Turbo/
├── MoE-Turbo.cmd                 # Windows 원클릭 실행 진입점
├── moe_turbo/                    # 가벼운 Python 호출 계층 (load / chat / image)
├── models/
│   └── qwen4_35b_a3b/            # 모델 매니페스트, 에셋 검증, 코덱·디코드 보조
├── inference/                    # 추론 코어 (단계별 독립 슬라이스)
│   ├── execute/                  #   실행 포트와 백엔드 (PolyStrata / llama.cpp)
│   ├── placement/                #   VRAM·RAM·하드웨어 통합 배치
│   ├── prefill/                  #   청킹, gather, GDN, PLE, 스트리밍 프리필
│   ├── experts/                  #   라우팅, 상주, 프리페치, 균형 및 콜드 스케줄링
│   ├── kv/                       #   계층형 KV, 콜드 스필, 사전 읽기
│   ├── speculation/              #   DFlash2 드래프트, 커밋 및 검증 정책
│   ├── decoding/                 #   샘플링과 출력 헤드
│   ├── vision/                   #   이미지·비디오 입력 처리
│   └── verification/             #   추론 측 검증 진입점
├── serving/                      # 표준 API 계층 (상호 의존 없음)
│   ├── openai/                   #   Chat Completions / Responses / Conversations
│   ├── anthropic/                #   Messages / count_tokens / thinking
│   ├── gemini/                   #   GenerateContent / Interactions / Files / Cache
│   ├── generation/               #   프로토콜 독립 생성 유스케이스와 포트
│   ├── resources/                #   세션·스트림 리소스 저장소
│   └── transport/                #   HTTP / SSE / WebSocket 전송
├── monitoring/
│   ├── console/                  #   모노크롬 다크 읽기 전용 터미널 대시보드
│   └── health/                   #   지표 수집 및 트레이스
├── windows/                      # 플랫폼 계층 및 단일 컴포지션 루트
│   ├── launch/                   #   composition.py, 빌드, 서버 실행
│   ├── machine/                  #   하드웨어 탐색, 토폴로지, 대역폭 보정
│   ├── maintenance/              #   로컬 네임드 파이프 운영 작업
│   └── setup/                    #   자동 설치, 진단, 엔진 선택, 증분 리빌드
├── upstream/                     # 고정된 업스트림 목록, 원 라이선스, 최소 패치 모음
├── verification/                 # 회귀 테스트, 상태 프로브, 능력 검증, 실측 기록
└── docs/                         # 설계·사용·구조·실측 문서
```

### 커스터마이징하려면 여기로 바로 가세요

| 바꾸고 싶은 것 | 열어볼 폴더 |
| :--- | :--- |
| 모델 에셋, 토크나이저, 인코딩 로직 | `models/qwen4_35b_a3b/` |
| 전문가 상주, 프리페치, 부하 균형, Doorbell | `inference/experts/` |
| 계층형 KV, NVMe 스필, 블록 사전 읽기 | `inference/kv/` |
| DFlash2 윈도우, 분기, 커밋 정책 | `inference/speculation/` |
| Prefill 스케줄링, GDN, PLE 로딩 | `inference/prefill/` |
| 실행 백엔드 또는 기본 하드웨어 배치 | `inference/execute/`, `inference/placement/` |
| OpenAI / Anthropic / Gemini 엔드포인트 | `serving/openai/`, `serving/anthropic/`, `serving/gemini/` |
| 대시보드 스타일 또는 읽기 전용 지표 | `monitoring/console/`, `monitoring/health/` |
| 시작 연결, 포트, 기본값, 보정 | `windows/launch/`, `windows/machine/` |
| 업스트림 엔진 패치 | `upstream/patches/`, `upstream/prepare.py` |

### 데이터 흐름 한눈에 보기

```mermaid
flowchart LR
    C[OpenAI / Anthropic / Gemini 클라이언트] --> S[로컬 API 서버]
    S --> R[요청·세션 슬라이스]
    R --> P[Prefill / Decode 스케줄러]
    P --> X[전문가 라우팅·프리페치]
    P --> K[3계층 KV·프리픽스 재사용]
    P --> V[DFlash2 드래프트·토큰 검증]
    X --> E[GPU 핫 전문가 + CPU 콜드 전문가]
    K --> M[VRAM / 고정 RAM / NVMe]
    V --> P
    E --> O[스트리밍 출력 + 읽기 전용 모니터]
    M --> O
```

인터랙티브 아키텍처 다이어그램은 [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html)에서 볼 수 있습니다.

---

## 몇 분 만에 실행하기

**Windows 10 / 11 x64** 환경이면 됩니다. 권장 사양은 **8 GB+ VRAM NVIDIA RTX 40 시리즈**(RTX 20 / 30 / 50도 지원하며 CUDA가 없으면 Vulkan / CPU로 자동 폴백), **32 GB RAM**, **NVMe SSD**입니다. **공백 없는 경로**(예: `D:\MoE-Turbo`)에 두세요.

가장 간단한 방법은 **`MoE-Turbo.cmd`** 더블클릭. 첫 실행 때 환경·엔진·모델 에셋을 자동으로 준비해 서버까지 띄우고, 다음부터는 바로 시작합니다.

PowerShell을 선호한다면:

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup      # 독립 .venv, 엔진, 모델 에셋 자동 준비
.\MoE-Turbo.cmd doctor     # 드라이버, 디스크, 툴체인, 모델 일괄 점검
.\MoE-Turbo.cmd start      # 백그라운드 서비스 시작 및 준비 대기
.\MoE-Turbo.cmd status     # 상태, 포트, 로그 경로 확인
```

자주 쓰는 명령:

```powershell
.\MoE-Turbo.cmd stop                       # 서비스 중지 및 VRAM 해제
.\MoE-Turbo.cmd rebuild                    # 네이티브 커널·패치 수정 후 증분 리빌드 (stop 후)
.\MoE-Turbo.cmd fill --context 1048576     # 1M 컨텍스트 경계 검사 (stop 후)
```

- 이미 모델 파일이 있다면 `--reuse D:\모델경로 --no-download`로 같은 볼륨에서 하드링크 재사용할 수 있습니다.
- MSVC / CUDA 빌드 도구가 없다면 `--stock` 옵션으로 고정판 CUDA 엔진을 바로 받습니다.
- 캐시, 임시 파일, Python 환경, 모델은 전부 프로젝트 폴더 안에만 저장되며 관리자 권한도 필요 없습니다. 문제 해결은 [docs/SETUP.md](docs/SETUP.md)를 참고하세요.

---

## 한 줄 Python으로 바로 호출

서버 없이 코드 안에서 바로 모델을 불러올 수 있습니다(8 GB GPU라면 먼저 `.\MoE-Turbo.cmd stop`으로 VRAM을 비워두세요):

```python
from moe_turbo import load

with load(context=65_536) as model:
    result = model.generate(
        "희소 전문가 라우팅이 빠르고 메모리를 아끼는 이유를 두 문장으로 설명해 주세요.",
        effort="off",
        max_tokens=128,
    )
    print(result.text)
```

VRAM, RAM, CPU 토폴로지, 컨텍스트 길이에 맞춰 배치를 자동으로 계산합니다. 직접 제어하려면 딕셔너리나 전체 `Plan`을 넘기면 됩니다. 스트리밍, 멀티턴 `Chat`, 도구 호출, 이미지 입력, 취소 제어는 [docs/USAGE.md](docs/USAGE.md)에 있습니다.

---

## 3사 네이티브 API와 읽기 전용 모니터

클라우드 중계 없이, 계정 없이, 로컬에서 바로 OpenAI·Anthropic·Gemini 표준 프로토콜을 제공합니다.

| 서비스 | 기본 주소 | 지원 범위 |
| :--- | :--- | :--- |
| 모니터 | `http://127.0.0.1:8090` | 모노크롬 블랙 터미널풍 읽기 전용 대시보드: 처리량, GPU / CPU, VRAM, KV, 캐시 적중 |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions, Responses, Conversations, WebSocket 스트리밍, 도구·취소 |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages, `count_tokens`, thinking, 도구·스트리밍 이벤트 |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent, `streamGenerateContent`, CachedContent, Files, Interactions |

기본적으로 루프백에만 바인딩되며, 내부망 모니터는 읽기 전용입니다. 시작·중지·드레인·리로드·캐시 정리는 Windows 로컬 작업으로만 허용됩니다. 첫 실행 시 생성되는 `.runtime/accounts.json`을 포함해 `.runtime/`, `.work/`는 커밋하지 마세요.

---

## 엔진 뒤에서 끌어올리는 기술

- **이기종 전문가 협업**: 핫 전문가는 VRAM에 고정하고 콜드 전문가는 연속 DDR5 위에서 CPU가 병렬 처리합니다. Doorbell과 프리페치로 대기 시간을 연산 뒤에 숨깁니다.
- **MFlashKV 방식 3계층 KV**: VRAM 핫 계층, 고정 RAM 웜 계층, NVMe 콜드 계층(Windows Overlapped I/O / IOCP)으로 1M 컨텍스트를 노트북에서 실제로 쓸 수 있게 만듭니다.
- **DFlash2 블록 투기 검증**: 드래프트가 여러 토큰을 먼저 제안하고 타깃 모델이 병렬 검증해, 맞으면 한 번에 통째로 확정합니다.
- **다세대 GPU 맞춤 적응**: RTX 20 / 30 / 40 / 50의 Tensor Core, 정밀도 경로, WDDM 고정 메모리를 동적으로 감지해 교체 가능한 실행 포트 뒤에서 최적화합니다.

더 깊은 설계 배경과 논문 정리는 [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md)와 [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md)에서 확인할 수 있습니다.

---

## 문서 더 보기

- **설치 및 사용**: [설치·운영](docs/SETUP.md) · [Python API](docs/USAGE.md)
- **구조와 로드맵**: [아키텍처·계약](docs/architecture/README.md) · [런타임 다이어그램](docs/architecture/current-runtime.html) · [반복 계획](docs/ITERATION_PLAN.md) · [리서치 핸드북](NEXT_GEN_OPTIMIZATION_RESEARCH.md)
- **검증 및 기록**: [실측 기록](docs/RESULTS.md) · [계측 규범](docs/MEASUREMENTS.md) · [정밀도·혼합 정밀도](docs/PRECISION_AND_MIXED_PRECISION.md) · [능력 검증](docs/ABILITY.md) · [프로토콜·연구 감사](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) · [팀 구성](docs/TEAM.md)

---

## 업스트림과 라이선스

이 프로젝트는 PolyStrata, llama.cpp, Chart.js 등 여러 오픈소스 컴포넌트를 재사용·통합하며, 각 컴포넌트는 원 라이선스를 유지합니다. 자세한 내용은 [upstream/LICENSE.PolyStrata](upstream/LICENSE.PolyStrata), [upstream/chartjs/LICENSE.md](upstream/chartjs/LICENSE.md), [upstream/](upstream/) 아래의 고정 목록과 패치 문서를 참고하세요.
