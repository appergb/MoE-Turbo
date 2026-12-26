<div align="center">

<img src="assets/icon.svg" alt="MoE-Turbo Icon" width="108" height="108" />

<h1>MoE-Turbo</h1>

<p><strong>35B クラスのスパース MoE モデルを 8 GB VRAM ノート PC に押し込み、それでもなお疾走する。</strong></p>

<p>
  Windows 向けローカル高性能 MoE 推論エンジン · フル 1M コンテキスト · 3 社ネイティブ API · クリーンなバーティカルスライス構造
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
  <strong>日本語</strong>
  &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a>
</p>

<p>
  <a href="#なぜ-moe-turbo-なのか"><strong>主な特長</strong></a>
  &nbsp;·&nbsp;
  <a href="#すっきりしたコード触りたい場所だけ触れる"><strong>構成とカスタマイズ</strong></a>
  &nbsp;·&nbsp;
  <a href="#数分で動かす"><strong>クイックスタート</strong></a>
  &nbsp;·&nbsp;
  <a href="#python-からそのまま呼び出す"><strong>Python API</strong></a>
  &nbsp;·&nbsp;
  <a href="#3-社ネイティブ-api-と読み取り専用モニタ"><strong>API・モニタ</strong></a>
  &nbsp;·&nbsp;
  <a href="#ドキュメント"><strong>ドキュメント</strong></a>
</p>

</div>

---

## なぜ MoE-Turbo なのか？

普通の Windows ノート PC で 35B モデルを動かそうとすると、これまで選択肢は二つしかありませんでした。VRAM 不足で落ちるか、遅すぎてウィンドウを閉じるかです。

**MoE-Turbo** はその壁を正面から突破します。ホットなエキスパートは GPU VRAM に常駐させ、コールドなエキスパートと階層化 KV はホスト RAM と NVMe へ逃がす。さらにプリフェッチ、DFlash2 ブロック投機検証、Windows ネイティブスケジューリングを束ねることで、**4090 もクラウド GPU も不要。コンテキストを切り詰める必要もありません。**

初期リリースは Qwen4-35B-A3B のようなスパース MoE アーキテクチャとコミュニティビルドを起点としつつ、コードベース自体は長く拡張・改造しやすい形で組まれています。

| | 特長 | 体感できること |
| :-: | :--- | :--- |
| ⚡ | **最高 186.67 tok/s Decode** | 8 GB VRAM ノート PC でも一気に流れ出す生成速度（従来の最高 180 前後から、冷却・環境が噛み合えば **186+** へ到達） |
| 💨 | **3,000+ tok/s コールド Prefill** | 16K 規模のリポジトリ、長いドキュメント、深い会話も放り込んですぐ動き出す |
| ♾️ | **フル 1,048,576 コンテキスト** | 全ポジションをそのまま保持。**切り詰めなし・要約でごまかしなし**。VRAM / ピン留め RAM / NVMe の 3 階層 KV が下支え |
| 🎯 | **99%+ Agent プレフィックスキャッシュ** | 複数ターンのコーディングやツール呼び出しでも、長い履歴をほぼ一瞬で再開 |
| 👁️ | **マルチモーダル＆フル機能対応** | テキスト・画像・動画・思考レベル・ツール呼び出しを最初から全部搭載 |
| 🛡️ | **本物のルーティング、ごまかしゼロ** | プリフェッチは先回り転送のみ、ドラフトは先読みのみ。最終ルーティングと各トークンの確定は常にターゲットモデルが判断 |
| ⇄ | **OpenAI / Anthropic / Gemini 対応** | 3 社のネイティブストリーミング API をローカルでそのまま提供。お気に入りのクライアントをすぐ接続可能 |
| 📂 | **すっきりしたコード、触りたい場所だけ触れる** | 機能別バーティカルスライスと交換可能な実行ポート。ポリシー 1 つ変えるのにリポジトリ中を探し回る必要なし |

> 実際の速度はドライバ、冷却、電源モード、バックグラウンド負荷によって変動します。同じノート PC でもコンディション次第で体感が変わります。

---

## すっきりしたコード、触りたい場所だけ触れる

速度以上にこだわっているのが、**クリーンな構造と明確な境界**です。リポジトリを開いた瞬間に「どこを触ればいいか」がわかります。

モジュールは機能と推論フェーズごとにバーティカルスライス化されており、プロトコル層はエンジン内部に触れず、ポリシー層は HTTP やモニタを知りません。具象実装の結合は `windows/launch/composition.py` の 1 か所に集約しています。

```text
MoE-Turbo/
├── MoE-Turbo.cmd                 # Windows ワンクリック起動エントリ
├── moe_turbo/                    # 軽量 Python API（load / chat / image）
├── models/
│   └── qwen4_35b_a3b/            # モデル定義・アセット検証・コーデック・デコード補助
├── inference/                    # 推論コア（フェーズ単位で独立）
│   ├── execute/                  #   実行ポートとバックエンド（PolyStrata / llama.cpp）
│   ├── placement/                #   VRAM・RAM・ハードウェア統合配置
│   ├── prefill/                  #   チャンク分割・gather・GDN・PLE・ストリーミング
│   ├── experts/                  #   ルーティング・常駐・プリフェッチ・負荷分散
│   ├── kv/                       #   階層化 KV・コールド退避・先読み
│   ├── speculation/              #   DFlash2 ドラフト・コミット・検証ポリシー
│   ├── decoding/                 #   サンプリングと出力ヘッド
│   ├── vision/                   #   画像・動画入力処理
│   └── verification/             #   推論側検証エントリ
├── serving/                      # 標準 API 層（相互依存なし）
│   ├── openai/                   #   Chat Completions / Responses / Conversations
│   ├── anthropic/                #   Messages / count_tokens / thinking
│   ├── gemini/                   #   GenerateContent / Interactions / Files / Cache
│   ├── generation/               #   プロトコル非依存の生成ユースケースとポート
│   ├── resources/                #   セッション・ストリーム資源ストア
│   └── transport/                #   HTTP / SSE / WebSocket トランスポート
├── monitoring/
│   ├── console/                  #   モノクロダークの読み取り専用ダッシュボード
│   └── health/                   #   メトリクス収集・トレース
├── windows/                      # プラットフォーム層＆唯一のコンポジションルート
│   ├── launch/                   #   composition.py・ビルド・サーバー起動
│   ├── machine/                  #   ハードウェア検出・トポロジ・帯域キャリブレーション
│   ├── maintenance/              #   ローカル名前付きパイプ運用操作
│   └── setup/                    #   自動導入・診断・エンジン選択・差分リビルド
├── upstream/                     # 固定済みアップストリーム定義・原ライセンス・最小パッチ群
├── verification/                 # 回帰テスト・状態プローブ・能力検証・実測アーカイブ
└── docs/                         # 設計・利用・構成・検証ドキュメント
```

### カスタマイズしたいときはここへ

| 変更したい内容 | 開くディレクトリ |
| :--- | :--- |
| モデル資産・トークナイザ・エンコード処理 | `models/qwen4_35b_a3b/` |
| エキスパート常駐・プリフェッチ・負荷分散・Doorbell | `inference/experts/` |
| 階層化 KV・NVMe スピル・ブロック先読み | `inference/kv/` |
| DFlash2 ウィンドウ・分岐・コミット制御 | `inference/speculation/` |
| Prefill スケジューリング・GDN・PLE 読み込み | `inference/prefill/` |
| 実行バックエンドやデフォルト配置戦略 | `inference/execute/`、`inference/placement/` |
| OpenAI / Anthropic / Gemini の各エンドポイント | `serving/openai/`、`serving/anthropic/`、`serving/gemini/` |
| モニタ画面の見た目や読み取り専用指標 | `monitoring/console/`、`monitoring/health/` |
| 起動時ワイヤリング・ポート・初期値・較正 | `windows/launch/`、`windows/machine/` |
| 上流エンジンのパッチ調整 | `upstream/patches/`、`upstream/prepare.py` |

### データフロー

```mermaid
flowchart LR
    C[OpenAI / Anthropic / Gemini クライアント] --> S[ローカル API サーバー]
    S --> R[リクエスト・セッション]
    R --> P[Prefill / Decode スケジューラ]
    P --> X[エキスパートルーティング・プリフェッチ]
    P --> K[3 階層 KV・プレフィックス再利用]
    P --> V[DFlash2 ドラフト・トークン検証]
    X --> E[GPU ホット + CPU コールド]
    K --> M[VRAM / ピン留め RAM / NVMe]
    V --> P
    E --> O[ストリーム出力 + 読み取り専用モニタ]
    M --> O
```

インタラクティブな構成図は [docs/architecture/current-runtime.html](docs/architecture/current-runtime.html) で確認できます。

---

## 数分で動かす

必要なのは **Windows 10 / 11 x64**、推奨は **8 GB 以上の NVIDIA RTX 40 シリーズ**（RTX 20 / 30 / 50 にも対応、CUDA 非搭載環境では Vulkan / CPU にフォールバック）、**32 GB RAM**、**NVMe SSD** です。**スペースを含まないパス**（例：`D:\MoE-Turbo`）に配置してください。

いちばん手軽なのは **`MoE-Turbo.cmd`** をダブルクリックするだけ。初回は環境・エンジン・モデル資産を自動で整えて起動し、2 回目以降はそのまま立ち上がります。

PowerShell から使う場合：

```powershell
cd D:\MoE-Turbo
.\MoE-Turbo.cmd setup      # 独立 .venv・エンジン・モデル資産を自動準備
.\MoE-Turbo.cmd doctor     # ドライバ・容量・ツールチェーン・モデルを一括診断
.\MoE-Turbo.cmd start      # バックグラウンド起動＆準備完了まで待機
.\MoE-Turbo.cmd status     # ステータス・ポート・ログ位置を表示
```

よく使うコマンド：

```powershell
.\MoE-Turbo.cmd stop                       # 停止して VRAM を解放
.\MoE-Turbo.cmd rebuild                    # ネイティブ算子・パッチ変更後の差分リビルド（要 stop）
.\MoE-Turbo.cmd fill --context 1048576     # 1M コンテキスト上限の境界チェック（要 stop）
```

- すでに手元にモデルがある場合は `--reuse D:\モデルフォルダ --no-download` で同一ボリュームからハードリンク再利用できます。
- MSVC / CUDA ビルド環境がない場合は `--stock` で固定版 CUDA エンジンをそのまま利用できます。
- キャッシュ・一時ファイル・Python 環境・モデルはすべてプロジェクト直下に閉じ込め、システム環境を汚さず管理者権限も不要です。詳細は [docs/SETUP.md](docs/SETUP.md) をご覧ください。

---

## Python からそのまま呼び出す

HTTP サーバーを立てず、スクリプト内から直接読み込めます（8 GB GPU では先に `.\MoE-Turbo.cmd stop` で VRAM を空けてください）：

```python
from moe_turbo import load

with load(context=65_536) as model:
    result = model.generate(
        "スパースなエキスパートルーティングが高速で省メモリな理由を 2 文で説明してください。",
        effort="off",
        max_tokens=128,
    )
    print(result.text)
```

VRAM・RAM・CPU トポロジ・コンテキスト長に応じて自動で配置を計画します。細かく制御したいときは辞書または `Plan` を渡してください。ストリーミング、`Chat`、ツール呼び出し、画像入力、キャンセル制御は [docs/USAGE.md](docs/USAGE.md) にまとめています。

---

## 3 社ネイティブ API と読み取り専用モニタ

クラウド中継なし、アカウント不要。OpenAI・Anthropic・Gemini の標準プロトコルをローカルから直接返します。

| サービス | デフォルト URL | 対応内容 |
| :--- | :--- | :--- |
| モニタ | `http://127.0.0.1:8090` | 銀塩ブラック調の読み取り専用ダッシュボード：スループット、GPU / CPU、VRAM、KV、キャッシュヒット |
| OpenAI | `http://127.0.0.1:8091/v1` | Chat Completions、Responses、Conversations、WebSocket ストリーミング、ツール・キャンセル |
| Anthropic | `http://127.0.0.1:8092/v1/messages` | Messages、`count_tokens`、thinking、ツール・ストリーミングイベント |
| Gemini | `http://127.0.0.1:8093/v1beta` | GenerateContent、`streamGenerateContent`、CachedContent、Files、Interactions |

デフォルトではループバックにのみバインドされ、LAN からのモニタは読み取り専用です。起動・停止・ドレイン・リロード・キャッシュ削除は Windows ローカル操作限定です。初回起動時に生成される `.runtime/accounts.json` など、`.runtime/` と `.work/` はコミットしないでください。

---

## エンジン内部のアプローチ

- **異種エキスパート協調**：ホットなエキスパートを VRAM に保ち、コールドなエキスパートは連続 DDR5 上で CPU が並列処理。Doorbell とプリフェッチで待機時間を計算の裏に隠します。
- **MFlashKV 着想の 3 階層 KV**：VRAM ホット層・ピン留め RAM ウォーム層・NVMe コールド層（Windows Overlapped I/O / IOCP）で、1M コンテキストを実用容量に落とし込みます。
- **DFlash2 ブロック投機検証**：ドラフトが複数トークン先読みし、ターゲットモデルが並列検証。当たりはまとめて採用します。
- **多世代 GPU 適応**：RTX 20 / 30 / 40 / 50 の Tensor Core、精度パス、WDDM ピン留め挙動を動的に検出し、交換可能な実行ポート越しに最適化します。

設計の背景と論文整理は [NEXT_GEN_OPTIMIZATION_RESEARCH.md](NEXT_GEN_OPTIMIZATION_RESEARCH.md) と [docs/ITERATION_PLAN.md](docs/ITERATION_PLAN.md) にまとめています。

---

## ドキュメント

- **導入と利用**：[セットアップ・運用](docs/SETUP.md) · [Python API](docs/USAGE.md)
- **設計とロードマップ**：[アーキテクチャと契約](docs/architecture/README.md) · [構成図（HTML）](docs/architecture/current-runtime.html) · [イテレーション計画](docs/ITERATION_PLAN.md) · [リサーチハンドブック](NEXT_GEN_OPTIMIZATION_RESEARCH.md)
- **検証と記録**：[実測記録](docs/RESULTS.md) · [計測仕様](docs/MEASUREMENTS.md) · [精度と混合精度](docs/PRECISION_AND_MIXED_PRECISION.md) · [能力検証](docs/ABILITY.md) · [プロトコル・調査監査](docs/ARCHITECTURE_AND_RESEARCH_AUDIT.md) · [チーム構成](docs/TEAM.md)

---

## アップストリームとライセンス

本プロジェクトは PolyStrata、llama.cpp、Chart.js などのオープンソースコンポーネントを再利用・統合しており、各コンポーネントは元のライセンスに従います。詳細は [upstream/LICENSE.PolyStrata](upstream/LICENSE.PolyStrata)、[upstream/chartjs/LICENSE.md](upstream/chartjs/LICENSE.md)、および [upstream/](upstream/) 配下の固定リストとパッチ一覧を確認してください。
