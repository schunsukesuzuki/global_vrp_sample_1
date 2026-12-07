# v0.4.1 更新手順

目的: v0.5のデータ選定を決めるため、固定revisionの全Manifestを調査する。目的関数Bは提案仕様のみ。既存の実験用dataset.json、原データcache、仮想環境、履歴DBは保持。JAXワーカー・MLX・E2B不要。

1. ZIPをDownloadsに保存。Docker Composeを停止（Native Workerは不要なので停止可）。

```bash
cd ~/Desktop/github/global_vrp_sample_1
docker compose down
archive="$HOME/Downloads/Global_Logistics_Scientific_Harness_v0.4.1_dataset_profiling.zip"
stage="$(mktemp -d)"
unzip -q "$archive" -d "$stage" && \
rsync -av --exclude='.env' --exclude='.venv*' --exclude='artifacts/' --exclude='data/' --exclude='metal-resolved.txt' \
  "$stage/logistics_scientific_harness_v0.4.1/" "$HOME/Desktop/github/global_vrp_sample_1/"
```

2. `docker compose up --build -d`。http://localhost:5173 を再読み込み。00 / Dataset profiling を確認。
3. CC BY-NC 4.0 / ODbL の条件を確認し、利用が許可されている場合のみチェック。固定revisionは前回と同じ。Run full dataset profile を押す。全Manifest行を取得・調査するため通信量・実行時間が増える。ブラウザは閉じてもAPIが稼働中なら処理継続。API停止時は中断扱いで証跡を保持。再開は新しいProfileとして実行。
4. 完了後、Raw coverage、地域・問題形式・容量・車両・時間制約の分布、候補Poolとmatched strataを確認。Download profile evidence ZIP を取得。部分結果は選定仕様の確定に利用しない。
5. Journalのprofile_finishedをReview directionでレビュー。旧来のRun experimentを実行する必要なし。実験データ選定・目的関数はまだ変えていない。

CLI代替（ComposeのAPIを停止して同時実行を避ける）:

```bash
python3 -m scripts.profile_routific --accept-noncommercial
```

既に原リポジトリをcloneしている場合は `--repo /path/to/route-quality-benchmark --revision <checkoutの40桁commit>` でgitの確定済みblobを読める。CLIのネットワーク取得失敗はexit 2 (partial) または非ゼロ (failed)。

データ再取得(import_routific)やMetalの再ビルドは不要。Profile機能は既存dataset.jsonがなくても動く。元の最適化モードのGate 0は変更していない。
