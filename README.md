# Global Logistics Studio
## Scientific Harness for Global Logistics Optimization — v0.1 PoC

Wismettac向けの研究開発デモ。VRPTWのNN＋OR、独立した数理評価、AIによる候補アルゴリズム変更、実験証跡・地域別検証・VLM説明・AIOps提案を一つの環境で扱います。Mac Studio 64GB / Apple Silicon を想定。

**現時点の検証範囲**: Python構文チェックとローカル単体テストのみ。Docker、PyVRP実ソルバー、E2B API、Mac Metal/MLX実機は本生成環境で未実行。依存関係のインストールや実機での調整が必要な可能性があります。モデル重み・実データ・APIキーは同梱していません。EARLI-inspiredの縮小実装でありNVIDIA原著の完全再現ではありません。

## 1. 最短起動（APIキー不要）

前提: Docker Desktop (Apple Silicon), Docker Compose v2。ZIPを展開し、ルートで実行。

```sh
cp .env.example .env
mkdir -p artifacts data/NA data/EU
docker compose up --build
```

http://localhost:5173 を開く。`Demo / OR + heuristic` を選び Run experiment。FastAPI Swagger は http://localhost:8000/docs 。初回の依存インストールにはネット接続が必要。合成のChicago周辺・Düsseldorf周辺データを使用し、北米validationとEU holdoutを分ける。デモではNN・E2B・基盤モデルは呼ばない。APIキー不要の比較基準モード。停止: `docker compose down`。

## 2. Macネイティブ JAX / Metal（EARLI-inspired）

Docker内ではMetalを直接使用しない。別ターミナルでmacOSネイティブに起動。`uv` と Python 3.12、対応macOSが必要。

```sh
# .env の WORKER_TOKEN を長いランダム値に変更してから実行
# 例: openssl rand -hex 32
bash scripts/native_setup.sh
bash scripts/start_native.sh
```

`native_setup.sh` は jax-metallib、Flax、Optax、Orbaxを独立venvに導入し、実機Metal smoke（JIT、scan、grad、vmapを含むRL、categorical、checkpoint restore）を実行する。`metal-resolved.txt` に解決済みバージョンを保存。動作環境の依存関係はここで固定し、既存JAX環境と混在させない。失敗した場合はGitHub/PyPIの対応バージョンを確認。CPU参照を試す場合は `JAX_PLATFORMS=cpu bash scripts/start_native.sh` と明示し、Metal実行とは区別する。

```sh
curl http://localhost:8100/health
```

backendが `mps` であることを確認し、Composeを `.env` 更新後に再作成する。UIの `Metal / EARLI-inspired` を選ぶ。RLのepisodesは12（smoke用。科学的比較は増やす）、budgetはJITを含むため最初は30～120秒程度を試す。短い予算ではwarm-startが棄却されても正常。Orbax checkpointは `artifacts/<run_id>/checkpoint/` に書く。JAXワーカーのGPUはMLXと共有されるため、最初はLLMを立ち上げず検証する。

## 3. E2B + open models / MLX

公開データだけをE2Bに送信することを明示的に許可する。E2Bはクラウドで実行されるため、完全オフラインではない。APIキーと利用料金が必要。業務データは送信しない。ローカル基盤モデルはMetal/MLXで推論する。

`.env` の `E2B_API_KEY`、`ALLOW_PUBLIC_E2B=1`、`LLM_MODEL`、`VLM_MODEL` を設定。モデルIDは候補であり利用可能なMLX形式に変更可能。API認証を使う場合は `LLM_API_KEY` / `VLM_API_KEY` を設定。

```sh
uv venv --python 3.12 .venv-mlx
uv pip install --python .venv-mlx/bin/python mlx-openai-server
# それぞれ別ターミナル
bash scripts/start_mlx.sh llm
bash scripts/start_mlx.sh vlm
# .env を読み直す
# 既存コンテナ停止の必要はない
docker compose up -d --build --force-recreate
```

`curl http://localhost:8081/v1/models` と `curl http://localhost:8082/v1/models` で確認。実際のserved model IDと.envを一致させる。モデルダウンロードにはディスクと通信が必要。メモリ不足なら8B等へ下げるか、手動で不要プロセスを停止する。ネイティブAPIはDockerから到達できるよう0.0.0.0にbindするため、Macのファイアウォールで外部接続を制限すること。

UIで `Agent / Metal + E2B + LLM/VLM`、初期budget 60–120秒、Agent iterations 1–2、RL episodes 12–50。Agentは公開NAケースの結果と差分をLLMに渡し、候補生成関数を提案、E2Bで各ケースを隔離実行する。E2B起動時間込みのため短いbudgetでは不利。失敗時は棄却として記録、別のローカル実行へ黙ってフォールバックしない。VLMは選択後のEU地図と定量結果を説明する。モデル設定やキー不足のエラーも明示する。

## 4. 北米・EUの実データ

同梱デフォルトは**合成データ**。実データはユーザー側で取得し、Routificの匿名化公開ベンチマークから単一デポ・同質車両・単一容量・単一時間窓・最大200配送先の厳格な部分集合を取り込む。元データのライセンス CC BY-NC 4.0 に従うこと（企業内/面接用途が許容されるか確認）。OSRM行列を使用、座標は匿名化されている。元のminimize_vehiclesフラグは保存するが、今回の実験目的は総移動秒数のみであり、元ベンチマークのランキング再現ではない。

```sh
git clone --depth 1 https://github.com/routific/route-quality-benchmark.git /tmp/route-quality-benchmark
python3 -m scripts.import_routific /tmp/route-quality-benchmark --count 3
```

各regionの `data/NA/*.json`、`data/EU/*.json` が存在すればそれを利用。対応条件を満たさないケースはスキップ。未確認のデータセット版ではimporter調整が必要な可能性あり。独自データも同じ契約で配置可能。`app/problem.py` を参照。公開利用が承認されていない独自データは `public:false` にし、AgentではE2Bへの送信を拒否する。学習データは現版では合成NA固定。データマニフェスト・SHA256・入力スナップショットを保存する。

## 5. 面接デモの流れ

1. Demo → OR単独・greedy warm start比較、制約とbudgetを確認。
2. Metal → Transformerの学習とNN初期解をORに渡す。NNが常に勝つとは限らないことも示す。
3. Agent → 反復の行をクリックし、アルゴリズム名・ソース・diff・判定・レビューを比較。
4. EU holdout → 経路、目的関数、制約、基準解、VLM説明、AIOps提案を見る。NAの経路は各iteration詳細から表示。
5. Evidence ZIP → 実行条件・入力・結果・Orbax・ソースを保存。最適化の性能値は実行で計算、画面には架空の改善率を埋め込まない。

## 6. テスト

```sh
docker compose run --rm api python -m pytest -q tests
```

Mac smokeは `scripts/native_setup.sh`。テストの実行状況は `docs/validation.md` 。数学的条件は `app/problem.py` の独立verifier、候補採用は `app/harness.py`。評価器をAgentの変更対象に含めない。

## 7. ソース構成

- `app/` — FastAPI、VRPTW、PyVRP、E2B/LLMアダプタ、評価・証跡・AIOps、空間レポート
- `worker/` — JAX/Flax/Optax REINFORCE policy、Orbax、Metal API
- `frontend/` — React/Vite、地図模式図・比較・差分・ZIP
- `scripts/` — ネイティブ起動、Metal smoke、実データimport
- `docs/architecture.md` — 要件、研究設計、限界、参照資料
- `docs/aws.md` / `docs/gcp.md` — クラウド固有の責務分離、デリバリー設計（未デプロイ）
- `artifacts/` — 実験履歴。削除・再実行は手動。単一プロセス・単一runのPoC、サーバ再起動時の自動復旧はない。
