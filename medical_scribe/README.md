# medical_scribe

診察を支える2つのStreamlitアプリがあります。

- **文字起こしアプリ**（`app.py`）: 診察の音声を文字にして、カルテの下書きを作ります。
- **問診アシスタント**（`monshin_app.py`）: 医師が患者さんの答えを入力すると、鑑別診断と次に聞くとよい質問を示します。

## 準備

どちらのアプリも、このフォルダの仮想環境（`.venv`）で動かします。

```bash
cd medical_scribe
source .venv/bin/activate
```

## 文字起こしアプリを起動する

```bash
streamlit run app.py --server.port 8501
```

ブラウザで http://localhost:8501 を開きます。

音声認識エンジンはサイドバーで選びます（初期値はAmiVoice 会話_医療）。外部のサービスを使うときは、先にAPIキーを環境変数に入れておきます。

| エンジン | 必要な環境変数 |
|---|---|
| AmiVoice | `AMIVOICE_API_KEY` |
| OpenAI gpt-transcribe | `OPENAI_API_KEY`（サイドバーで入力しても可） |
| mlx-whisper | なし（Mac上で動く） |

SOAPの下書きをOpenDolphinに送る場合は `DOLPHIN_PASSWORD` も必要です（`DOLPHIN_URL` と `DOLPHIN_USER` は省略すると既定値を使います）。

## 問診アシスタントを起動する

先にOllamaを起動し、モデルを入れておきます（初期値は `gpt-oss:20b`）。

```bash
ollama pull gpt-oss:20b
```

文字起こしアプリと同時に使えるよう、別のポートで起動します。

```bash
streamlit run monshin_app.py --server.port 8502
```

ブラウザで http://localhost:8502 を開きます。LLMはMac上のOllamaで動くので、入力した内容はMacの外に出ません。

## 止める

起動したターミナルで `Ctrl+C` を押します。

## NEJM症例でLLMの診断を比較する（`eval/eval_ddx.py`）

NEJMの症例の病歴を複数のLLMに渡して鑑別診断を出させ、成績を比べるプログラムです。アプリの鑑別診断（文字起こしアプリの⑧、問診アシスタント）で使うモデルを選ぶのに使いました。

### 何をするか

- 症例ごとに、同じ病歴を各モデルに渡し、鑑別診断と最終診断を答えさせます。
- 次の2つを自動で数えます。
  - 最終診断が正解と一致したか
  - 正解の診断名が、出力のどこか（鑑別診断の中など）に含まれていたか
- 診断名の表記ゆれ（バセドウ病とGraves病など）は自動では判定しきれません。一致しなかったものは「要目視」とし、全出力をCSVに残すので、医師が確認します。

### 使うデータ

- `eval/NEJM_dataset8.json`: NEJMの症例記録を構造化した15症例（病歴・鑑別診断・最終診断など）です。`--data` を省略するとこれを使います。
- `eval/test_cases_20.json`: 短い20症例です。軽く試すときに使います。
- `--data` で、同じ形（`[{"病歴": ..., "最終診断": ...}, ...]`）のJSONを指定することもできます。

### 起動する

Ollamaを起動し、比べたいモデルを入れておきます。

```bash
cd medical_scribe/eval
source ../.venv/bin/activate
python eval_ddx.py --models gpt-oss:20b qwen3:14b --num-predict 8192 --num-ctx 16384 --n 15 --out result.csv
```

1症例につき1モデルで1分ほどかかります（gpt-oss:20b で約50秒）。途中で止めても、同じ `--out` で実行し直すと、終わった症例は飛ばして続きから進みます。

### よく使うオプション

| オプション | 意味 |
|---|---|
| `--models` | 比べるモデル（必須）。Ollamaのモデル名を並べる |
| `--n` | 評価する症例数（初期値 20） |
| `--out` | 結果を書き出すCSV |
| `--num-predict` / `--num-ctx` | 出力と入力の上限。考える型のモデル（gpt-oss、Qwen3）は `8192` / `16384` に増やす |
| `--think` | 考える量（gpt-oss は low/medium/high）。初期値はアプリと同じ設定 |
| `--truncate 0.4` | 病歴の前半4割だけを渡し、決め手の検査結果を伏せて難しくする |

モデル名の頭に付けると、次の比べ方もできます。

- `openai:モデル名`: OpenAIのモデル（環境変数 `OPENAI_API_KEY` が必要）。症例の文章がOpenAIに送られるので、公開された症例や架空の症例だけに使ってください。
- `team:モデル名`: 振り分け→専門医→反論→まとめ、のチームで検討させます（研究用）。
- `seq:モデル名`: 病歴の前半だけを見せ、AIが質問や検査を自分で依頼しながら診断に迫ります（`--seq-start`、`--seq-turns`）。

全部のオプションは `python eval_ddx.py --help` で見られます。

### 結果を見る

```bash
python show_results.py result.csv            # 症例ごとに、正解と各モデルの最終診断を並べる
python show_results.py result.csv --case 12  # 症例12の、各モデルの出力全文を見る
```

これまでの比較では、gpt-oss:20b、medgemma:27b、qwen3:14b の順に成績がよかったため、アプリの初期値は gpt-oss:20b にしています。
