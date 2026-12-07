# llm-finetuning

NEJMの症例記録を構造化した713症例で **Llama-3.1-Swallow-8B-Instruct-v0.5** をファインチューニングし、鑑別診断を出すモデル **swallow-8b-nejm** を作ったときのプログラムとデータです。

- 学習は Google Colab の GPU で、量子化せずに（bf16 のまま）LoRA で行いました。
- できたモデルを 4bit（Q4_K_M）に量子化して Mac の Ollama に入れ、`medical_scribe` のアプリや評価スクリプトから使っています。

## 名前の対応

同じモデルが、場所によって違う名前で呼ばれています。

| 場所 | 名前 |
|---|---|
| 元のモデル（Hugging Face） | `tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5` |
| 学習したLoRAアダプタ（Googleドライブ） | `MyDrive/tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5-nejm/` |
| 量子化したファイル（ドライブ直下と Mac の `~/models/`） | `swallow-nejm-q4_k_m.gguf`（約4.9GB） |
| Ollama のモデル名（アプリ・評価で使う名前） | `swallow-8b-nejm` |

以前「qwen3-8b-NEJM」と呼んでいたのはこのモデルです。Qwen3 ではなく Swallow（Llama 3.1）がもとになっています。

## ファイル

| ファイル | 内容 | Googleドライブでの元の名前 |
|---|---|---|
| `finetune_swallow_nejm.ipynb` | 学習のノートブック | `Colab Notebooks/量子化なし.ipynb` |
| `quantize_swallow_nejm.ipynb` | 学習したLoRAを元のモデルに合わせ、GGUF に変えて Q4_K_M に量子化するノートブック | `Colab Notebooks/Untitled5.ipynb` |
| `data/NEJM_dataset6.json` | 学習データ。NEJMの症例記録を構造化した713症例（病歴・問題表現・鑑別診断・検証的推論・最終診断） | `nejm_json2/NEJM_dataset6.json` |
| `Modelfile` | 量子化したモデルを Ollama に登録する設定 | （Mac の `~/models/Modelfile`） |

2つのノートブックは、ドライブにあったものを実行結果ごとそのままコピーしています。変えたのは、`git config` のセルにあったメールアドレスを `you@example.com` にした1か所だけです。

## 学習データの形

学習ノートブックの中で、1症例を次の会話にしてから学習しています。

```
system    : あなたは医師を支援する医療AIです。病歴を読み、鑑別診断を挙げ、検証的推論を行い最終診断を考えてください。
user      : '病歴': （病歴）
assistant : '問題表現':（問題表現）
            '鑑別診断':（鑑別診断）
            '検証的推論': （検証的推論）
            '最終診断': （最終診断）
```

指示文と病歴の渡し方は、`medical_scribe/app.py` と `medical_scribe/eval/eval_ddx.py` がこのモデルを呼ぶときと同じです。片方だけ変えると、学習の効果が出にくくなります。

## 手順

### 1. 学習する（`finetune_swallow_nejm.ipynb`）

1. `data/NEJM_dataset6.json` を、Googleドライブの `MyDrive/nejm_json2/` に置きます。
2. Colab でノートブックを開き、ランタイムのGPUを **A100** にします（8Bを量子化せずに扱うので、L4 や T4 ではメモリが足りません）。
3. 上から順に実行します。最初のセルは、GitHub に保存するための準備です（Colab の「シークレット」の `GITHUB_TOKEN` を使います）。使わない場合は飛ばしてください。
4. `torchao` の互換性エラーが出たら、ノートブックの最後の説明に従って `torch` を入れ直し、ランタイムを再起動します。
5. 学習したLoRAアダプタは、ドライブの `MyDrive/tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5-nejm/` に保存されます。

学習の設定:

| 項目 | 値 |
|---|---|
| 元のモデル | `tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5`（bf16、量子化なし） |
| LoRA | r=16、alpha=8、dropout=0.05、注意機構と全結合層のすべて |
| データの分け方 | 学習用 570症例、検証用 143症例（8:2、seed=42） |
| 学習 | 1周、学習率 2e-5、バッチ4 × 勾配蓄積4 |
| 最大長 | 8192トークン |
| 学習する部分 | 答え（assistant）だけ。会話の形（チャットテンプレート）の答えの部分を `{% generation %}` で囲んで指定 |
| 使うライブラリ | transformers、TRL（SFTTrainer）、PEFT |

ノートブックに残っている前回の結果は、36回の更新に約22分（A100）、学習の損失 1.54 でした。

### 2. 量子化する（`quantize_swallow_nejm.ipynb`）

1. LoRA を元のモデルに合わせ、1つのモデルにします（`/content/merged`）。
2. llama.cpp で GGUF（f16）に変えます。
3. 4bit（Q4_K_M）に量子化し、ドライブ直下に `swallow-nejm-q4_k_m.gguf` を保存します。

合わせる作業は CPU で行うので、GPU がなくても動きます（ただし時間がかかります）。

### 3. Mac の Ollama に登録する

1. ドライブの `swallow-nejm-q4_k_m.gguf` を、`Modelfile` と同じ場所に置きます（今あるものは `~/models/` にあります）。
2. 登録します。

```bash
ollama create swallow-8b-nejm -f Modelfile
ollama run swallow-8b-nejm   # 動くか試す
```

### 4. 成績を確かめる

`medical_scribe` の比較プログラムで、ファインチューニングしていない Swallow（`swallow-8b`）と比べます。NEJM_dataset8（15症例）は、学習データに入っていない症例です。

```bash
cd ../medical_scribe/eval
source ../.venv/bin/activate
python eval_ddx.py --models swallow-8b-nejm swallow-8b --num-ctx 16384 --n 15 --out nejm_ft.csv
python show_results.py nejm_ft.csv
```

ファインチューニングしていない Swallow は、`ollama pull hf.co/mmnga/Llama-3.1-Swallow-8B-Instruct-v0.5-gguf:Q4_K_M` で入れ、`ollama cp` で `swallow-8b` という名前にしています。

モデル名に `nejm` が入っていると、アプリと評価スクリプトは学習データと同じ指示文のままモデルを呼びます。名前を変えるときは `nejm` を残してください。

## 注意

- 学習用の713症例と、評価用の NEJM_dataset8（15症例）や `medical_scribe/eval/test_cases_20.json` には、同じ病歴の症例はありません（2026-12-07 に確認）。ただし、IgA血管炎と高安動脈炎は、病歴は違いますが同じ診断名の症例が学習データにもあります。
- ドライブの `llama-3.1-swallow-8b-nejm-finetune/` には、36・72・108回目の途中保存（checkpoint）が残っています。ノートブックの最後の実行は1周（36回）なので、108回まで進めた別の実行もあったようです。
- Mac の `~/models/swallow-nejm-lora/` は、名前に反して Qwen3-4B 用の LoRA です。このモデルとは関係ありません。
