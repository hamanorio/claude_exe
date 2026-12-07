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
