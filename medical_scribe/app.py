"""
診察音声 → カルテ下書き プロトタイプ

機能:
1. 音声ファイルをアップロードしてWhisperで文字起こし(セグメント単位のタイムスタンプ・信頼度付き)
2. 信頼度の低いセグメントを色分け表示し、クリックでその部分の音声を再生
3. テキストの内容(質問/症状の訴え等のパターン)から医師/患者の発言を推測する、
   テキストベースの話者推定(音声の話者分離なしで試す簡易な方法)
4. LLMによる文脈補正をかけ、話者推定後のテキストとの差分をハイライト表示
   (黄色=既存箇所の修正、赤=LLMが新たに追加した可能性のある箇所)
5. 信頼度スコアでは検知できない「文法的には自然だが非定型的な表現」を、
   別の視点のLLM呼び出しで検出(例:「右の奥が痛む」のような曖昧な身体部位表現)
6. (オプション)pyannote.audioによる音声レベルの話者分離(医師/患者の発言区別、SPEAKER_00/01のラベル付け)
7. カルテ下書きから重要所見を構造化チェックリストとして抽出し、側性(右/左/不明)等を
   自由文に埋め込まず、医師が個別に確認・選択する形で表示
8. ②③④⑤のLLM処理をOpenAI APIの代わりにローカルのSwallowモデルで実行する選択肢
   (実在患者データを扱う際の越境移転の問題を避けるため)
9. 確認済みの所見から、Ollamaのモデル(初期値はgpt-oss:20b)で鑑別診断の参考を出す
   (最終判断は医師。出力に病歴に無い数値・検査名があれば⚠で示す)

使い方(Google Colab):
    !pip install streamlit openai-whisper openai pyannote.audio transformers accelerate
    !streamlit run app.py &
    !npx localtunnel --port 8501
    (表示されたURLを開く。パスワードを聞かれたら `!wget -q -O - ipv4.icanhazip.com` の出力を使う)

話者分離を使うには、事前に以下が必要です:
    1. https://huggingface.co/pyannote/speaker-diarization-3.1 の利用規約に同意
    2. https://huggingface.co/pyannote/segmentation-3.0 の利用規約に同意
    3. Hugging Faceのアクセストークン(Read権限)を発行し、サイドバーに入力

ローカルLLM(Swallow)を使う場合の注意:
    - Whisper(ASR)とSwallow(8B)を同時にGPUに載せるため、VRAM使用量に注意
    - 初回はモデルのダウンロードに時間がかかる
    - ベースのInstructモデル(ファインチューニング前)を推奨。鑑別診断用にファインチューニング
      したモデルは、汎用的な補正・抽出タスクには偏りが出る可能性があるため

使い方(ローカル環境):
    pip install streamlit openai-whisper openai pyannote.audio transformers accelerate
    streamlit run app.py

使い方(Mac / Apple Silicon、メモリ16GB想定):
    Swallow 8Bをbf16のままtransformersで載せると約16GBでメモリが足りないため、
    4bit量子化(GGUF)したモデルをOllamaで動かし、文字起こしはmlx-whisperを使う。
    1. Ollamaをインストール(https://ollama.com)
    2. Swallow 8B InstructのGGUF(Q4_K_M推奨)をHugging Faceで探し、Ollamaに取り込む
         ollama pull hf.co/<ユーザー名>/<GGUFリポジトリ名>:Q4_K_M
       またはダウンロードしたGGUFから:
         echo "FROM ./ファイル名.gguf" > Modelfile && ollama create swallow-8b -f Modelfile
    3. pip install streamlit mlx-whisper openai pykakasi
       (日本語特化の kotoba-whisper も使う場合: pip install transformers torch)
    4. streamlit run app.py
       サイドバーで「Whisperエンジン = mlx-whisper」「LLM = ローカル(Ollama・Mac向け)」を選び、
       Ollamaのモデル名(`ollama list` で表示される名前)を入力する
"""

import difflib
import json
import os
import platform
import re
import sys
import tempfile
import threading
import time
import urllib.request

import streamlit as st
from openai import OpenAI

# torch / transformers / whisper は使うバックエンドを選んだときだけ読み込む
# (Mac + Ollama + mlx-whisper の構成ではインストール不要にするため)

OLLAMA_URL = "http://localhost:11434/api/chat"
IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"

st.set_page_config(page_title="診察音声→カルテ下書き プロトタイプ", layout="wide")


@st.cache_resource
def load_local_llm(model_path: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    return model, tokenizer


def generate_with_local_llm(prompt: str, model_path: str, max_new_tokens: int = 1024) -> str:
    """ローカルのSwallowモデルで生成する。クラウドAPIに患者データを送らずに済む。"""
    import torch

    model, tokenizer = load_local_llm(model_path)
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    with torch.no_grad():
        output = model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.15,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = output[0][inputs.shape[-1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def unload_ollama(model_name: str) -> None:
    """Ollamaに読み込まれているモデルをメモリから外す(次に使うときは自動で再読み込みされる)。
    16GBのMacでは、文字起こし中にSwallow(約5GB)が載ったままだとメモリが足りなくなるため。
    """
    try:
        req = urllib.request.Request(
            OLLAMA_URL.replace("/api/chat", "/api/generate"),
            data=json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass  # Ollamaが起動していない等。文字起こし自体には影響しない


def unload_all_ollama(keep: str = "") -> list:
    """Ollamaに読み込まれているモデルをすべてメモリから外し、外したモデル名を返す。
    ⑧の診断支援モデルや、評価スクリプトで使ったモデルが残っていると、
    16GBのMacでは文字起こしがメモリ不足で大幅に遅くなるため。
    keep に指定したモデルは外さない(これから使うモデルを読み込み直さずに済むように)。
    """
    try:
        with urllib.request.urlopen(OLLAMA_URL.replace("/api/chat", "/api/ps"), timeout=5) as res:
            loaded = [m.get("name") or m.get("model") for m in json.loads(res.read().decode("utf-8")).get("models", [])]
    except Exception:
        return []  # Ollamaが起動していない等
    keep_names = {keep, f"{keep}:latest"} if keep else set()
    unloaded = [name for name in loaded if name not in keep_names]
    for name in unloaded:
        unload_ollama(name)
    return unloaded


OLLAMA_MAX_TOKENS = 2048  # 1回の生成の上限。ローカルLLMが同じ文を繰り返し続けて終わらないのを防ぐ


# 答える前に「考える」型のモデル。補正・抽出には深い推論は要らず、考える分だけ遅くなるので減らす。
# Qwen3 は考える機能を切れる(False)。GPT-OSS は切れないので一番少ない "low" にする
THINKING_MODEL_SETTINGS = {"qwen3": False, "gpt-oss": "low"}


def thinking_setting(model_name: str):
    for prefix, value in THINKING_MODEL_SETTINGS.items():
        if model_name.lower().startswith(prefix):
            return value
    return None


def strip_thinking(text: str) -> str:
    """古いOllamaでは、考えた過程が <think>…</think> として出力に混ざるので取り除く。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:  # 考えている途中で上限に達した
        text = text.split("<think>")[0]
    return text.strip()


def generate_with_ollama(
    prompt: str,
    model_name: str,
    json_mode: bool = False,
    system: str = "",
    max_tokens: int = OLLAMA_MAX_TOKENS,
    num_ctx: int = 8192,
) -> str:
    """Mac上のOllama(量子化済みSwallow)で生成する。データはMacの外に出ない。
    生成結果を少しずつ受け取る(ストリーミング)ので、全体に時間がかかっても途中で
    タイムアウトしない(タイムアウトは「300秒間なにも返ってこない」場合だけ)。
    """
    think = thinking_setting(model_name)
    if think is False:
        # 古いOllamaは think の指定を無視するので、Qwen3自身が理解する「考えない」合図も付ける
        prompt += "\n/no_think"
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": prompt})
    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "options": {
            "temperature": 0,
            "repeat_penalty": 1.15,
            "num_ctx": num_ctx,
            "num_predict": max_tokens,
        },
    }
    if json_mode:
        payload["format"] = "json"
    if think is not None:
        payload["think"] = think
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    parts = []
    with urllib.request.urlopen(req, timeout=300) as res:
        for line in res:
            if not line.strip():
                continue
            job = getattr(BACKGROUND_JOB, "job", None)
            if job is not None and job.get("cancel"):
                raise BackgroundCancelled()  # 接続を閉じるとOllama側の生成も止まり、③にすぐ順番が回る
            msg = json.loads(line.decode("utf-8"))
            piece = msg.get("message", {}).get("content", "")
            parts.append(piece)
            if msg.get("done"):
                record_ollama_stats(model_name, msg)
                break
            # JSONモードでは、JSONを閉じた後も空白を上限まで出し続けることがあるため、
            # JSONとして完成した時点で受け取りを打ち切る(接続を閉じるとOllama側の生成も止まる)
            if json_mode and "}" in piece and is_complete_json(strip_thinking("".join(parts))):
                break
    # 新しいOllamaでは考えた過程は message["thinking"] に分かれて届くので、content だけを使う
    return strip_thinking("".join(parts))


# 裏で動いている⑤の抽出(スレッドごと)。止める指示が出たら、Ollamaからの受け取りを途中で打ち切る
BACKGROUND_JOB = threading.local()


class BackgroundCancelled(Exception):
    pass


# Ollamaが処理の最後に返す内訳(読み込み・指示文の読み取り・書き出しの時間)を残しておき、
# どこに時間がかかったかを画面に出せるようにする
OLLAMA_STATS = []


def record_ollama_stats(model_name: str, msg: dict) -> None:
    ns = 1e9
    OLLAMA_STATS.append(
        {
            "thread": threading.get_ident(),
            "time": time.time(),
            "model": model_name,
            "load": msg.get("load_duration", 0) / ns,
            "prompt_tokens": msg.get("prompt_eval_count", 0),
            "prompt_sec": msg.get("prompt_eval_duration", 0) / ns,
            "out_tokens": msg.get("eval_count", 0),
            "out_sec": msg.get("eval_duration", 0) / ns,
            "total": msg.get("total_duration", 0) / ns,
        }
    )
    del OLLAMA_STATS[:-200]


def collect_ollama_stats(since: float, thread_id: int) -> list:
    return [x for x in OLLAMA_STATS if x["time"] >= since and x["thread"] == thread_id]


def describe_ollama_stats(stats: list, wall_seconds: float) -> str:
    """「抽出にかかった時間」の内訳。合計とOllamaの処理時間の差は、他の処理(④など)を待っていた時間。"""
    if not stats:
        return ""
    load = sum(x["load"] for x in stats)
    p_tok, p_sec = sum(x["prompt_tokens"] for x in stats), sum(x["prompt_sec"] for x in stats)
    o_tok, o_sec = sum(x["out_tokens"] for x in stats), sum(x["out_sec"] for x in stats)
    work = load + p_sec + o_sec
    speed = f"・{o_tok / o_sec:.1f}トークン/秒" if o_sec else ""
    text = (
        f"内訳: モデルの読み込み {load:.0f}秒 / 指示文と会話の読み取り {p_sec:.0f}秒({p_tok}トークン)"
        f" / 書き出し {o_sec:.0f}秒({o_tok}トークン{speed})"
    )
    # 合計から実際の処理時間を引いた残りは、Ollamaが他の処理(③④や別の画面からの依頼)を
    # 終えるのを待っていた時間。Ollamaは同じモデルへの依頼を順番に(または速さを分け合って)処理する
    if wall_seconds - work > 10:
        text += f" / 待ち時間 {wall_seconds - work:.0f}秒(Ollamaが他の処理を終えるのを待っていた可能性)"
    return text


def is_complete_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False


def extract_json_block(text: str) -> dict:
    """ローカルLLMはOpenAIのJSONモードのような強制力が無いため、
    出力の中からJSONオブジェクトらしき部分を正規表現で探して解析する。
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def run_llm(prompt: str, backend: str, api_key: str, local_model_path: str) -> str:
    if backend == "ローカル(Swallow)":
        return generate_with_local_llm(prompt, local_model_path)
    if backend == "ローカル(Ollama・Mac向け)":
        return generate_with_ollama(prompt, local_model_path)
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


MLX_WHISPER_REPOS = {
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
}


@st.cache_resource
def load_whisper_model(model_size: str):
    import whisper

    if not hasattr(whisper, "load_model"):
        # 同名の別パッケージ(pip の "whisper")が入っていると、この状態になる
        raise RuntimeError(
            "openai-whisper が見つかりません。Macではサイドバーで「mlx-whisper」を選んでください。"
            "openai-whisper を使う場合は `pip uninstall whisper && pip install openai-whisper` を実行してください。"
        )
    return whisper.load_model(model_size)


KOTOBA_DEFAULT_MODEL = "kotoba-tech/kotoba-whisper-v2.0"


@st.cache_resource
def load_kotoba_pipeline(model_id: str):
    import torch
    from transformers import pipeline

    if torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    elif torch.cuda.is_available():
        device, dtype = "cuda:0", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    return pipeline("automatic-speech-recognition", model=model_id, torch_dtype=dtype, device=device)


def load_audio_16k(audio_path: str):
    """ffmpegでファイルを直接読み、16kHzモノラルの波形にする。
    transformersに「ファイルのパス」を渡すと内部でパイプ経由でffmpegに流すため、
    m4a(iPhone・Macのボイスメモ等)のように末尾に目次情報がある形式を読めないことがある。
    """
    import subprocess

    import numpy as np

    cmd = ["ffmpeg", "-nostdin", "-i", audio_path, "-f", "s16le", "-ac", "1", "-ar", "16000", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="ignore").strip().splitlines()[-3:]
        raise RuntimeError("ffmpegで音声を読み込めませんでした: " + " / ".join(err))
    return np.frombuffer(proc.stdout, np.int16).astype(np.float32) / 32768.0


def transcribe_kotoba(audio_path: str, model_id: str) -> dict:
    """日本語に特化して学習されたWhisper系モデル(kotoba-whisper)で文字起こしする。
    出力をopenai-whisperと同じ形({"text", "segments"})にそろえる。
    このモデルは信頼度(avg_logprob)を返さないので、セグメントの信頼度は「なし」になる。
    医学用語ヒント(initial_prompt)は使わない(用語の補正は①-2の音照合で行う)。
    """
    pipe = load_kotoba_pipeline(model_id)
    out = pipe(
        {"raw": load_audio_16k(audio_path), "sampling_rate": 16000},
        chunk_length_s=15,
        # 16GBのMacでは一度に複数区間を処理するとメモリを使い切りやすいので1区間ずつにする
        batch_size=1,
        return_timestamps=True,
        generate_kwargs={"language": "ja", "task": "transcribe"},
    )
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()  # 次の処理(Swallow等)のためにGPUメモリを返す
    except Exception:
        pass
    segments, last_end = [], 0.0
    for chunk in out.get("chunks", []):
        start, end = chunk.get("timestamp", (None, None))
        start = last_end if start is None else start
        end = start if end is None else end
        text = chunk.get("text", "").strip()
        if text:
            segments.append({"start": start, "end": end, "text": text, "avg_logprob": None})
        last_end = end
    return {"text": "".join(seg["text"] for seg in segments), "segments": segments}


@st.cache_resource
def mlx_worker():
    """mlx-whisper専用のスレッド(1本)。MLXは処理するスレッドが変わると
    「There is no Stream(cpu, 0) in current thread」で止まるが、Streamlitは画面を更新するたびに
    別のスレッドでスクリプトを動かすため、文字起こしは常にこの同じスレッドで行う。
    """
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-whisper")


def release_mlx_whisper() -> None:
    """文字起こしが終わったら、mlx-whisperのモデル(large-v3-turboで約1.5GB)をメモリから外す。
    mlx-whisperはモデルを使い回すために持ち続けるが、16GBのMacでは②以降のQwen3(約9GB)と
    合わせてメモリが足りなくなり、SSDを使うスワップで抽出が数倍遅くなるため。
    次の文字起こしでは自動で読み込み直される(数秒)。MLXは同じスレッドで扱う必要があるので専用スレッドで行う。
    """

    def free():
        holder = getattr(sys.modules.get("mlx_whisper.transcribe"), "ModelHolder", None)
        if holder is not None:
            holder.model = None
            holder.model_path = None
        import gc

        gc.collect()
        try:
            import mlx.core as mx

            clear = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
            clear()
        except Exception:
            pass

    try:
        mlx_worker().submit(free).result()
    except Exception:
        pass  # 解放できなくても文字起こしの結果には影響しない


OPENAI_ASR_ENGINE = "OpenAI API(gpt-transcribe)"
AMIVOICE_ENGINE = "AmiVoice API"


def transcribe_openai_api(audio_path: str, medical_terms: str, model: str, api_key: str) -> dict:
    """OpenAIの音声認識APIで文字起こしし、Whisperと同じ形({"text", "segments"})にそろえる。
    APIは本文しか返さないので、セグメントの時刻は概算、信頼度は「なし」になる。
    """
    import openai_asr

    text = openai_asr.transcribe_text(audio_path, medical_terms, model=model, api_key=api_key)
    duration = len(load_audio_16k(audio_path)) / 16000
    return {"text": text, "segments": openai_asr.to_segments(text, duration)}


def transcribe(
    audio_path: str, medical_terms: str, model_size: str, engine: str = "openai-whisper", api_key: str = "", nolog: bool = True
):
    initial_prompt = f"これは医師と患者の診察会話です。次のような医学用語が含まれます: {medical_terms}"
    if engine == OPENAI_ASR_ENGINE:
        return transcribe_openai_api(audio_path, medical_terms, model_size, api_key)
    if engine == AMIVOICE_ENGINE:
        import amivoice_asr

        # model_size にAmiVoiceのエンジン名(-a-medical 等)が入っている
        return amivoice_asr.transcribe(audio_path, engine=model_size, api_key=api_key, nolog=nolog)
    if engine == "kotoba-whisper(日本語特化)":
        return transcribe_kotoba(audio_path, model_size)
    if engine == "mlx-whisper":
        # Apple SiliconのGPUで動く。出力形式(segments/avg_logprob等)はopenai-whisperと同じ
        import mlx_whisper

        return mlx_worker().submit(
            mlx_whisper.transcribe,
            audio_path,
            path_or_hf_repo=MLX_WHISPER_REPOS[model_size],
            language="ja",
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
        ).result()
    model = load_whisper_model(model_size)
    result = model.transcribe(
        audio_path,
        language="ja",
        initial_prompt=initial_prompt,
        condition_on_previous_text=False,
    )
    return result


def split_utterances(segments) -> list:
    """Whisperのセグメント(無音で区切られた単位)を、さらに句点・疑問符で文に分ける。
    話者の交代は文の途中では起きにくいので、この単位ごとに話者を割り当てる。
    """
    units = []
    for seg in segments:
        for part in re.split(r"(?<=[。？?！!])", seg["text"]):
            part = part.strip()
            if part:
                units.append(part)
    return units


def infer_speakers_from_text(segments, backend: str, api_key: str, local_model_path: str) -> str:
    """音声レベルの話者分離を使わず、発言内容の文脈だけから医師/患者を推測する。
    質問・所見の提示(医師)と症状の訴え(患者)というパターンの違いを手がかりにする。

    LLMには番号付きの文を渡し、番号ごとの話者だけを答えさせる。本文はプログラム側で
    組み立て直すので、LLMが文の区切りを勝手に変えたり、本文を書き換えたりできない。
    """
    units = split_utterances(segments)
    all_labels = {}
    # 長い会話は SPEAKER_CHUNK 文ずつに分けて推定する(ローカルLLMの入力・出力の上限と速度のため)。
    # 区切り目の判断が崩れないよう、直前の数文とその推定結果を文脈として添える。
    for start in range(0, len(units), SPEAKER_CHUNK):
        chunk = units[start : start + SPEAKER_CHUNK]
        context = "\n".join(
            f"{all_labels.get(j + 1, '不明')}：{units[j]}" for j in range(max(0, start - 3), start)
        )
        all_labels.update(
            label_speaker_chunk(chunk, start, context, backend, api_key, local_model_path)
        )

    lines = []
    for i, unit in enumerate(units):
        speaker = all_labels.get(i + 1, "不明")
        if lines and lines[-1][0] == speaker:
            lines[-1][1] += unit
        else:
            lines.append([speaker, unit])
    return "\n".join(f"{sp}：{text}" for sp, text in lines)


SPEAKER_CHUNK = 40  # 話者推定で一度にLLMへ渡す文の数
CHUNK_CHARS = 1200  # ③④⑤で一度にLLMへ渡す文字数の目安
MAX_CANDIDATE_TERMS = 300  # ③④の指示文に載せる用語の上限(会話の部分ごとに、読みが近い語だけを選んだうえでの上限)


def hint_terms(text: str, candidate_terms) -> list:
    """③④でLLMに手がかりとして渡す用語。用語リスト全体ではなく、この部分の会話と読みが近い語だけにする
    (リストが大きくなっても指示文が長くならず、速く、LLMも関係のない語に置き換えにくい)。"""
    try:
        return sound_match.relevant_terms(text, candidate_terms, limit=MAX_CANDIDATE_TERMS)
    except ImportError:  # 読みの変換(pykakasi)が無い環境では、先頭から上限まで
        return list(candidate_terms)[:MAX_CANDIDATE_TERMS]
MAX_CORRECTION_LEN = 15  # ③で1件として受け付ける「元の表記」の最大文字数(語句単位に限る)
FINDINGS_CHUNK_CHARS = 2500  # ⑤で一度に渡す文字数。長い指示文を毎回読ませる回数を減らして速くする
CORRECTION_CHUNK_CHARS = 2500  # ③(修正箇所の一覧だけを出力させる)で一度に渡す文字数


def label_speaker_chunk(chunk, offset, context, backend, api_key, local_model_path) -> dict:
    numbered = "\n".join(f"{offset + i + 1}. {u}" for i, u in enumerate(chunk))
    context_block = f"【直前の会話(参考。回答は不要)】\n{context}\n\n" if context else ""
    prompt = f"""以下は、医師と患者の診察会話の文字起こしを、文ごとに番号を付けて並べたものです。
各文が「医師」と「患者」のどちらの発言かを、前後の流れから判断してください。

判断の手がかり:
- 医師: 質問する、診察・検査の説明をする、所見や検査結果を述べる、それらへの短いコメント(「高いですね」等)
- 患者: 質問に答える、自分の症状・生活・気持ちを話す
- 「〜なんですけど」「〜があります」のように自分の体のことを話している文は患者です
- 話者は1文ごとに交代するとは限りません。同じ人が続けて何文も話すことはよくあります。
  特に医師は、質問の後に「〜とか、〜とか」と例を挙げて質問を続けたり、
  挨拶の後に続けて質問したり、測定値を言った後に感想を続けたりします。

【例】
1. おはようございます。
2. 今日はどうしましたか？
3. 咳が止まらなくて。
4. 熱はありますか？
5. 寒気がするとか、だるいとか。
6. 昨日から少し寒気があります。
7. 体温を測りますね38度2分です
8. 高めですね
回答:
1: 医師
2: 医師
3: 患者
4: 医師
5: 医師
6: 患者
7: 医師
8: 医師

出力は1行に1つ、「番号: 医師」または「番号: 患者」の形式だけで、全ての番号について答えてください。本文は書かないでください。

{context_block}【文字起こし】
{numbered}

【回答】
"""
    output = run_llm(prompt, backend, api_key, local_model_path)
    valid = range(offset + 1, offset + len(chunk) + 1)
    labels = {}
    for m in re.finditer(r"(\d+)\s*[.:：、)]\s*(医師|患者)", output):
        if int(m.group(1)) in valid:
            labels[int(m.group(1))] = m.group(2)
    return labels


def split_into_chunks(text: str, max_chars: int = CHUNK_CHARS) -> list:
    """長い会話を、行(話者ごとの発言)の区切りで max_chars 程度ずつに分ける。
    1行が長すぎる場合は句点で分ける(分けた文同士は改行を入れずにつなぐ)。"""
    pieces = []  # (文字列, 前に改行が必要か)
    for line in text.splitlines():
        if len(line) <= max_chars:
            pieces.append((line, True))
        else:
            sents = [p for p in re.split(r"(?<=[。！？!?])", line) if p]
            pieces += [(p, i == 0) for i, p in enumerate(sents)]
    chunks, cur = [], ""
    for piece, newline in pieces:
        if cur and len(cur) + len(piece) > max_chars:
            chunks.append(cur)
            cur = ""
        cur = piece if not cur else cur + ("\n" if newline else "") + piece
    if cur:
        chunks.append(cur)
    return chunks


def correct_with_llm(
    raw_text, backend, api_key, local_model_path, medical_terms="", progress=None, candidate_terms=()
):
    """長い会話は分割して補正し、つなぎ直す。progress(i, n) で進み具合を知らせる。"""
    # 出力は修正箇所の一覧だけで短いので、③は大きめの単位で分けて呼び出し回数を減らす
    chunks = split_into_chunks(raw_text, max_chars=CORRECTION_CHUNK_CHARS)
    out = []
    for i, c in enumerate(chunks):
        if progress:
            progress(i, len(chunks))
        out.append(correct_chunk_with_llm(c, backend, api_key, local_model_path, medical_terms, candidate_terms))
    if progress:
        progress(len(chunks), len(chunks))
    return "\n".join(out)


def correct_chunk_with_llm(
    raw_text: str, backend: str, api_key: str, local_model_path: str, medical_terms: str = "", candidate_terms=()
) -> str:
    """誤変換の箇所だけを「誤 → 正」の形でLLMに答えさせ、プログラム側で本文に当てはめる。
    全文を書き直させる方式より出力が短いので、ローカルLLMでも数倍速い。
    また、本文に実在する語しか置き換えないので、LLMが文を削ったり書き足したりできない。
    """
    prompt = f"""以下は、医師と患者の診察会話を音声認識で文字起こししたテキストです。
音声認識特有の誤変換(医学用語が、似た音の別の言葉や漢字になっている等)を探してください。

誤変換の典型例(同じ音・似た音の別の漢字や単語になっている):
- 「関節」と「間接」、「意志」と「医師」のような同音異義語の取り違え
- 医学用語が、意味の通らない一般語の組み合わせになっているもの
  (例:「心房最同」→「心房細動」、「指示異常賞」→「脂質異常症」)

この会話には、次のような用語が出てくる可能性があります(医師が事前に指定したもの):
{medical_terms}

誤変換は、次の医学用語のどれかが別の字や似た音の語になっていることが多いです(修正後の候補):
{"、".join(hint_terms(raw_text, candidate_terms))}

【例】
文字起こし:
患者：咳が出て、竹が絡みます
医師：胸の音を聞きますね、指定ラ音があります。善則の既往はありますか
誤変換の一覧:
竹 → 痰
指定ラ音 → 湿性ラ音
善則 → 喘息

答え方:
- 見つけた誤変換を1行に1つ、「元の表記 → 修正後の表記」の形で書いてください。
- 元の表記は、テキスト中の文字をそのまま(一字一句同じに)書き写してください。
- 聞き取れなかった内容を推測で補うことや、言い回しを整えることはしないでください。
- 確信が持てない箇所は書かないでください。
- 句読点(、。？)の追加や修正は不要です。文全体を書き写さず、間違っている語だけを書いてください。
- 誤変換が無ければ「なし」とだけ書いてください。

【文字起こし】
{raw_text}

【誤変換の一覧】
"""
    output = run_llm(prompt, backend, api_key, local_model_path)
    return apply_llm_corrections(raw_text, output, frozenset(candidate_terms))


def apply_llm_corrections(text: str, llm_output: str, protected_terms=frozenset()) -> str:
    """LLMが挙げた「誤 → 正」のうち、本文に実在する語の置き換えだけを適用する。
    話者ラベルや改行には触れない。次の提案は誤変換の修正ではないので適用しない:
    - 修正後が空(削除)
    - 元の語をそのまま含む書き足し(例:「甲状腺」→「甲状腺の薬」)や、その逆の削り
    - 元の語が用語リストにある正しい医学用語(例:「甲状腺」を別の語にする)
    書き足しを本文中の同じ語すべてに当てはめると、会話全体が壊れるため。"""
    for line in llm_output.splitlines():
        line = re.sub(r"^\s*(?:[-・*]|\d+[.)、])\s*", "", line).strip()
        parts = re.split(r"\s*(?:→|->|=>|⇒)\s*", line, maxsplit=1)
        if len(parts) != 2:
            continue
        wrong, right = (p.strip().strip("「」『』\"'") for p in parts)
        if not wrong or not right or wrong == right or wrong not in text:
            continue
        if wrong in ("医師", "患者") or "：" in wrong or ":" in wrong:
            continue  # 話者ラベルは書き換えさせない
        if is_punctuation_only(wrong, right) or len(wrong) > MAX_CORRECTION_LEN:
            continue  # 句読点だけの修正や、文ごとの書き直しは誤変換の修正ではないので使わない
        if wrong in right or right in wrong:
            continue  # 書き足し・削りは誤変換の修正ではない
        if wrong in protected_terms:
            continue  # 正しい医学用語は書き換えない
        text = text.replace(wrong, right)
    return text


def parse_correction_dict(raw: str) -> list:
    """「誤→正」を1行に1つ書いた辞書を読み取る。"""
    rules = []
    for line in raw.splitlines():
        parts = re.split(r"\s*(?:→|->|=>)\s*", line.strip(), maxsplit=1)
        if len(parts) == 2 and parts[0] and parts[1]:
            rules.append((parts[0], parts[1]))
    return rules


def apply_correction_dict(text: str, rules: list, applied: dict) -> str:
    """医師が登録した誤変換を機械的に置き換える。LLMと違って、登録した以外の変更は一切しない。"""
    for wrong, right in rules:
        n = text.count(wrong)
        if n:
            text = text.replace(wrong, right)
            applied[f"{wrong}→{right}"] = applied.get(f"{wrong}→{right}", 0) + n
    return text


@st.cache_resource
def load_diarization_pipeline(hf_token: str):
    from pyannote.audio import Pipeline

    return Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )


def diarize(audio_path: str, hf_token: str):
    pipeline = load_diarization_pipeline(hf_token)
    diarization = pipeline(audio_path)
    turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        turns.append((turn.start, turn.end, speaker))
    return turns


def assign_speakers(segments, turns):
    """各Whisperセグメントに、時間的に最も重なりが大きい話者ラベルを付与する。"""
    labeled = []
    for seg in segments:
        seg_start, seg_end = seg["start"], seg["end"]
        best_speaker, best_overlap = None, 0.0
        for t_start, t_end, speaker in turns:
            overlap = min(seg_end, t_end) - max(seg_start, t_start)
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = speaker
        labeled.append({**seg, "speaker": best_speaker or "不明"})
    return labeled


SPEAKER_COLORS = {
    "SPEAKER_00": "#1f77b4",
    "SPEAKER_01": "#d62728",
    "SPEAKER_02": "#2ca02c",
}


def speaker_badge(speaker: str) -> str:
    color = SPEAKER_COLORS.get(speaker, "#888888")
    return f"<span style='background-color:{color}; color:white; padding:2px 8px; border-radius:4px; font-size:0.85em;'>{speaker}</span>"


def confidence_badge(avg_logprob) -> str:
    if avg_logprob is None:
        return "⚪ 信頼度なし"
    if avg_logprob < -1.0:
        return "🔴 低信頼"
    elif avg_logprob < -0.5:
        return "🟡 中信頼"
    else:
        return "🟢 高信頼"


def check_vague_terms(text: str, backend: str, api_key: str, local_model_path: str, candidate_terms=()) -> dict:
    """長い会話は分割してチェックし、指摘をまとめる。
    返り値: {"flags": 指摘の一覧(parse_vague_flags の形), "raw": LLMの出力全文}"""
    outputs = [
        check_vague_terms_chunk(c, backend, api_key, local_model_path, candidate_terms) for c in split_into_chunks(text)
    ]
    outputs = [o for o in outputs if o and not o.startswith(NO_FLAG_PHRASE)]
    raw = "\n\n".join(outputs) if outputs else NO_FLAG_PHRASE + "。"
    return {"flags": parse_vague_flags(raw, text), "raw": raw}


def check_vague_terms_chunk(text: str, backend: str, api_key: str, local_model_path: str, candidate_terms=()) -> str:
    terms = "、".join(hint_terms(text, candidate_terms))
    term_hint = f"\n誤認識された医学用語の正しい形は、次の用語のどれかであることが多いです:\n{terms}\n" if terms else ""
    prompt = f"""以下は、医師と患者の診察会話を音声認識で文字起こししたテキストです。
次の2種類の箇所を探して、音声認識の誤りの可能性があるとして指摘してください。

1. 意味の通らない語句: 診察の会話として文脈上ありえない単語や、医学用語が崩れたように見える語句
   (例:「心房最同」「左の配に影」のように、一般語の組み合わせとしても医学用語としても不自然なもの)
2. 医師の発言の中の曖昧な部位表現: 診察所見として、身体のどこかが特定できないもの
   (例:医師が「奥のほうに」「あのへんに」と言っていて、部位が分からないもの)
{term_hint}
患者が自分の症状を自分の言葉で表した表現(「ズキズキする」「キラキラした光」「重い感じ」など)は、
症状の性質を伝える大切な情報なので、曖昧として指摘しないでください。
会話なので、話し言葉が口語的なのは自然です。言い回しが口語的というだけでは指摘しないでください。
また、医学的に正しく使われている語(例:「発作」「前兆」「圧痛」)を別の語に言い換える提案はしないでください。

答え方:
- 1つの指摘を1行で、次の形で書いてください。前置きや見出し、箇条書きの記号は不要です。
  要確認｜元の語句｜修正候補｜理由
- 元の語句は、テキスト中の文字を一字一句そのまま、問題の語を含む短い範囲(2〜10文字程度)で書き写してください。
- 修正候補は、音が近く文脈に合う正しい語句を1つ書いてください。元の語句と同じ範囲を置き換える形にします。
  確信が持てない場合や、曖昧な部位表現の場合は「なし」と書いてください。
- 数字(脈拍、血圧、検査値、日付など)は推測で直さず、修正候補は「なし」にしてください。
- 文を1つずつ確認し、見落としが無いようにしてください。問題のない文は書かないでください。
- 該当箇所が無い場合は「特に気になる曖昧な表現はありません」とだけ答えてください。

【例】
要確認｜心房最同｜心房細動｜医学用語が崩れている
要確認｜奥のほうに｜なし｜医師の所見で部位が特定できない

【文字起こし】
{text}

【要確認の一覧】
"""
    return drop_contradicting_none(run_llm(prompt, backend, api_key, local_model_path))


def parse_vague_flags(output: str, text: str) -> list:
    """④の出力(要確認｜元の語句｜修正候補｜理由)を読み取る。
    返り値: [{"phrase", "suggestion"(無ければ""), "reason", "count"(本文中の出現数)}]
    - 元の語句が本文に見つからない指摘も残すが(count=0)、置き換えの対象にはしない。
    - 数字が変わる候補は採用させない(脈拍「212回」→「112回」のような推測の修正を防ぐ)。
    """
    flags, seen = [], set()
    for line in output.splitlines():
        line = re.sub(r"^\s*(?:[-*・]|\d+[.)．])\s*", "", line.strip())
        cells = [c.strip().strip("「」『』\"'*` ") for c in re.split(r"[｜|]", line)]
        if cells and cells[0].startswith("要確認"):
            cells = cells[1:]
        if len(cells) < 2 or not cells[0] or cells[0] in ("元の語句",):
            continue
        phrase = cells[0]
        suggestion = cells[1] if len(cells) > 1 else ""
        reason = "｜".join(cells[2:]) if len(cells) > 2 else ""
        if suggestion in ("なし", "無し", "-", "—", "不明", phrase):
            suggestion = ""
        if suggestion and re.findall(r"[0-9０-９]+", phrase) != re.findall(r"[0-9０-９]+", suggestion):
            suggestion = ""
            reason = (reason + " " if reason else "") + "(数字は推測で直さないため、候補は出しません)"
        if phrase in seen:
            continue
        seen.add(phrase)
        flags.append({"phrase": phrase, "suggestion": suggestion, "reason": reason, "count": text.count(phrase)})
    return flags


def apply_vague_fixes(text: str, flags: list, accepted: dict) -> str:
    """④で採用にチェックした候補で、元の語句を置き換える(同じ語句が何回出ても全部)。
    長い語句から先に置き換え、短い語句が長い語句の一部を壊さないようにする。"""
    chosen = [f for i, f in enumerate(flags) if accepted.get(i) and f["suggestion"]]
    for f in sorted(chosen, key=lambda f: -len(f["phrase"])):
        text = text.replace(f["phrase"], f["suggestion"])
    return text


NO_FLAG_PHRASE = "特に気になる曖昧な表現はありません"


def drop_contradicting_none(text: str) -> str:
    """指摘を挙げた後に「特に気になる表現はありません」と付け足す矛盾した出力を整える。"""
    rest = text.replace(NO_FLAG_PHRASE + "。", "").replace(NO_FLAG_PHRASE, "").strip()
    return rest if rest else NO_FLAG_PHRASE + "。"


LATERALITY_OPTIONS = ["不明", "右", "左", "両側", "なし(左右関係なし)"]


def normalize_laterality(value) -> str:
    """LLMの表記ゆれ(「なし」「左右関係なし」「両方」等)を選択肢に揃える。
    ローカルLLMは指定どおりの文字列を返さないことがあり、そのまま「不明」に
    落とすと、左右の概念が無い所見まで「不明」と表示されてしまうため。
    """
    v = str(value or "").strip().replace("（", "(").replace("）", ")")
    if v in LATERALITY_OPTIONS:
        return v
    if "関係" in v or v in ("なし", "無し", "該当なし", "N/A", "-"):
        return "なし(左右関係なし)"
    if "両" in v:
        return "両側"
    if v.startswith("右"):
        return "右"
    if v.startswith("左"):
        return "左"
    return "不明"


# 左右の概念が無いことが明らかな所見。ローカルLLMは指示しても「不明」を返すことが
# あるため、項目名にこれらの語を含む場合はプログラム側で「なし」に揃える。
NO_LATERALITY_KEYWORDS = [
    "動悸", "体重", "発汗", "汗", "暑がり", "寒がり", "食欲", "発熱", "体温", "倦怠",
    "イライラ", "不眠", "月経", "脈", "血圧", "呼吸数", "SpO2", "TSH", "FT3", "FT4",
    "検査", "採血", "血液", "過敏", "頻度", "周期", "関連", "既往",
]


# 左右がありうる部位・所見。LLMが「なし(左右関係なし)」と答えても、医師が選べるよう「不明」に戻す。
LATERAL_KEYWORDS = [
    "震え", "振戦", "麻痺", "しびれ", "痺れ", "痛", "腫", "浮腫", "眼", "目", "耳",
    "手", "足", "腕", "脚", "肺", "乳房", "甲状腺", "関節",
]


def apply_laterality_rules(findings: list) -> list:
    for f in findings:
        item = str(f.get("item", ""))
        if any(k in item for k in NO_LATERALITY_KEYWORDS):
            f["laterality"] = "なし(左右関係なし)"
        elif any(k in item for k in LATERAL_KEYWORDS) and normalize_laterality(f.get("laterality")) == "なし(左右関係なし)":
            f["laterality"] = "不明"
    return findings


def is_paraphrased(item: str, text: str) -> bool:
    """項目名が会話中に見当たらない(LLMが別の用語に言い換えた)かを判定する。
    項目名の漢字・カタカナ2文字の並びが1つも本文に無ければ「言い換え」とみなす。
    例: 患者が「キラキラした光」と言っただけなのに項目名が「光視症」になっている場合。
    """
    chunks = re.findall(r"[\u4e00-\u9fff\u30a0-\u30ffA-Za-z0-9]+", item)
    bigrams = [c[i : i + 2] for c in chunks for i in range(max(1, len(c) - 1))]
    return bool(bigrams) and not any(b in text for b in bigrams)


def extract_structured_findings(text: str, backend: str, api_key: str, local_model_path: str, progress=None) -> list:
    """長い会話は分割して抽出し、同じ項目名の重複を除いてまとめる。progress(i, n) で進み具合を知らせる。"""
    merged, seen = [], set()
    chunks = split_into_chunks(text, max_chars=FINDINGS_CHUNK_CHARS)
    for i, c in enumerate(chunks):
        if progress:
            progress(i, len(chunks))
        for f in extract_findings_chunk(c, backend, api_key, local_model_path):
            key = re.sub(r"\s", "", str(f.get("item", "")))
            if key and key not in seen:
                seen.add(key)
                merged.append(f)
    if progress:
        progress(len(chunks), len(chunks))
    return merged


def cancel_background_findings() -> None:
    """裏の⑤の抽出を止める(今のブロックが終わった時点で止まる)。"""
    job = st.session_state.pop("bg_findings", None)
    if job:
        job["cancel"] = True


@st.cache_resource
def findings_worker():
    """⑤の所見抽出を裏で動かすためのスレッド(1本)。"""
    from concurrent.futures import ThreadPoolExecutor

    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="findings")


def start_background_findings(text: str, backend: str, api_key: str, local_model_path: str) -> dict:
    """②の直後に⑤の抽出を裏で始める。医師が③④を見ている間に進むので、⑤での待ち時間が減る。
    裏のスレッドからは画面(st.*)を触らず、進み具合は辞書に書くだけにする。
    """
    job = {"source": text, "start": time.time(), "progress": (0, 0), "model": local_model_path or backend}

    def on_progress(i, n):
        # 止める指示が出ていれば、次のブロックに進む前に終える(③のLLM補正とOllamaを取り合わないように)
        if job.get("cancel"):
            raise BackgroundCancelled()
        job["progress"] = (i, n)

    def run():
        BACKGROUND_JOB.job = job
        try:
            if backend == "ローカル(Ollama・Mac向け)":
                unload_all_ollama(keep=local_model_path)  # ⑧のモデル等が残っているとメモリ不足で遅くなる
            result = extract_structured_findings(text, backend, api_key, local_model_path, progress=on_progress)
        finally:
            BACKGROUND_JOB.job = None
        job["seconds"] = time.time() - job["start"]
        job["stats"] = collect_ollama_stats(job["start"], threading.get_ident())
        return result

    job["future"] = findings_worker().submit(run)
    return job


def extract_findings_chunk(text: str, backend: str, api_key: str, local_model_path: str) -> list:
    """自由文のカルテ下書きから、診断に直結する重要所見を構造化して抽出する。
    側性(左右)や所見の有無を、自由文に埋め込まず個別項目として扱うことで、
    LLMが「不明」を正直に選べるようにし(自由文要約では確認済みの通り機能しなかった)、
    医師が1項目ずつ確認する運用を可能にする。
    出力はJSONではなく「項目名｜側性｜内容｜確信度」の1行1所見にしている。ローカルLLMは
    1秒に十数文字しか書けないため、JSONのキー名や長い選択肢を毎回書かせると、それだけで
    抽出時間が倍近くになる(内容は同じで、書き方だけを短くしたもの)。
    """
    prompt = f"""以下はカルテ下書きです。診断・治療方針に直結する重要な所見を抽出してください。
患者が訴えた症状・変化(食欲・睡眠・排便・気分など)と、医師が述べた身体所見(皮膚・脈・頸部など)と検査結果は、
軽そうに見えても省略せず、1つずつ別の項目として挙げてください。
項目名は会話中の言葉に基づけてください。会話に出ていない診断名や専門用語に置き換えないでください
(例:患者が「胸がしめつけられる」と言っただけなら「胸のしめつけ感」とし、「狭心症」とはしない)。

1行に1所見を、次の形式で書いてください。前置き・説明・見出しは書かないでください。
項目名｜側性｜内容｜確信度

- 内容: テキストに書かれている内容をそのまま短く書く(例: 「TSHが著明に低下」→ 低下)。
  「不明」は、その情報が本当にテキストに無い場合だけ使う。書かれていることを「不明」にするのは、推測で埋めるのと同じくらい有害です。
- 側性: 右/左/両側/なし/不明 のどれか。
  疼痛・麻痺・浮腫・感覚障害・腫脹のように左右どちらかに起こりうる所見は、明記されていれば 右/左/両側、明記されていなければ 不明。
  動悸・体重減少・発熱・血液検査値のように、そもそも左右の概念が無い所見は 常に なし。
- 確信度: テキストに明確な記載があれば 高、表現が曖昧・間接的な推測を含むなら 低。

【例】
テキスト: "TSHが著明に低下していて、右下肺野に湿性ラ音を聴取した。"
出力:
TSH｜なし｜低下｜高
肺野の異常音｜右｜湿性ラ音｜高

【カルテ下書き】
{text}
"""
    raw_output = run_llm(prompt, backend, api_key, local_model_path)
    return apply_laterality_rules(parse_findings_lines(raw_output))


FINDING_CONFIDENCE = {"高": "high", "低": "low", "high": "high", "low": "low"}


def parse_findings_lines(output: str) -> list:
    """「項目名｜側性｜内容｜確信度」の行を所見のリストにする。
    モデルが指示に従わずJSONで答えた場合も読めるようにしておく。
    """
    if '"findings"' in output:
        data = extract_json_block(output)
        if data.get("findings"):
            return data["findings"]
    findings = []
    for line in output.splitlines():
        # 箇条書きの記号・番号と、表形式で書かれた場合の両端の「|」を外す
        line = re.sub(r"^\s*(?:[-*・]|\d+[.)．])\s+", "", line.strip()).strip("|｜ ")
        cells = [c.strip(" *`") for c in re.split(r"[｜|]", line)]
        if len(cells) < 3 or not cells[0] or cells[0] in ("項目名", "項目") or set(cells[0]) <= set("-: "):
            continue  # 見出し行・表の区切り線・説明文は読み飛ばす
        findings.append(
            {
                "item": cells[0],
                "laterality": cells[1],
                "value": cells[2] or "不明",
                "confidence": FINDING_CONFIDENCE.get(cells[3] if len(cells) > 3 else "", "low"),
            }
        )
    return findings


def highlight_diff_html(raw_text: str, corrected_text: str) -> str:
    sm = difflib.SequenceMatcher(None, raw_text, corrected_text)
    html_parts = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        seg = corrected_text[j1:j2]
        if tag == "equal":
            html_parts.append(seg)
        elif tag == "insert":
            html_parts.append(
                f"<span style='background-color:#ffcccc' title='生の音声認識結果には存在しなかった箇所'>{seg}</span>"
            )
        elif tag == "replace":
            html_parts.append(
                f"<del style='color:#999'>{raw_text[_i1:_i2]}</del>"
                f"<span style='background-color:#fff3b0' title='音声認識結果が修正された箇所'>{seg}</span>"
            )
        elif tag == "delete":
            # LLMが消した箇所。情報の欠落(例:「著明に」が消えて程度が分からなくなる)に気づけるよう表示する
            html_parts.append(
                f"<del style='background-color:#e0e0ff' title='LLMが削除した箇所'>{raw_text[_i1:_i2]}</del>"
            )
    # 改行を表示に反映し、話者ごとの行が1段落につながって読みにくくならないようにする
    return "".join(html_parts).replace("\n", "<br>")


# 音の照合に使う、診療科を問わない基本的な医学用語。サイドバーで追加・ファイル読み込みができる。
DEFAULT_SOUND_TERMS = """診察 問診 触診 聴診 視診 打診 皮膚 発汗 多汗 暑がり 寒がり 動悸 息切れ 倦怠感
食欲 食欲不振 食欲亢進 体重減少 体重増加 発熱 頭痛 腹痛 胸痛 背部痛 腰痛 嘔気 嘔吐 下痢 便秘 血便
浮腫 振戦 しびれ めまい 失神 咳嗽 喀痰 呼吸困難 喘鳴 月経不順 不順 甲状腺 腫大 びまん性 結節
眼球突出 頻脈 徐脈 不整脈 心房細動 血圧 脈拍 呼吸音 心雑音 湿性ラ音 浸潤影 胸水 著明 軽度 中等度 高度
遊離T4 遊離T3 血液検査 採血 尿検査 心電図 圧痛 反跳痛 筋性防御 腹部膨満 黄疸 貧血 蕁麻疹 発疹
呂律 構音障害 顔面神経麻痺 片麻痺 意識障害 片頭痛 緊張型頭痛 群発頭痛 前兆 閃輝暗点 光過敏 音過敏 脂質異常症 糖尿病 高血圧 既往歴 家族歴 服薬 内服 頓服"""

# 同じフォルダの sound_match.py を、どこから起動しても読み込めるようにする
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ddx_agents  # noqa: E402
import dolphin_link  # noqa: E402
import review_log  # noqa: E402
import sound_match  # noqa: E402
from sound_match import (  # noqa: E402
    apply_sound_replacements,
    find_sound_alike,
    list_term_files,
    load_term_file,
    parse_term_list,
    to_reading_tokens,
)

# 用語リストの索引づくりは時間がかかるので、同じ用語リストなら作り直さない
build_sound_index = st.cache_resource(sound_match.build_sound_index)


PUNCTUATION = set("。、，．,.!?！？ 　\n")


def group_changes(old_text: str, new_text: str, max_gap: int = 1) -> list:
    """③の前後のテキストを、採用・却下を選べる「修正」の単位に分ける。
    文字単位の差分は細切れになるため(例:「美満腺の主題」→「びまん性の腫大」が
    「美満腺」「主題」の2つに割れる)、間の一致部分が max_gap 文字以下(既定は1文字。「の」等)なら1つの修正にまとめる。
    戻り値: ("equal", 文字列) または ("change", 元の文字列, 修正後の文字列) のリスト
    """
    ops = difflib.SequenceMatcher(None, old_text, new_text, autojunk=False).get_opcodes()
    parts = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            parts.append(["equal", old_text[i1:i2]])
        elif parts and parts[-1][0] == "change":
            parts[-1][1] += old_text[i1:i2]
            parts[-1][2] += new_text[j1:j2]
        elif len(parts) >= 2 and parts[-2][0] == "change" and len(parts[-1][1]) <= max_gap:
            gap = parts.pop()[1]
            parts[-1][1] += gap + old_text[i1:i2]
            parts[-1][2] += gap + new_text[j1:j2]
        else:
            parts.append(["change", old_text[i1:i2], new_text[j1:j2]])
    return [tuple(p) for p in parts]


def is_punctuation_only(old: str, new: str) -> bool:
    strip = lambda t: "".join(c for c in t if c not in PUNCTUATION)
    return strip(old) == strip(new)


def build_reviewed_text(parts: list, accepted: dict) -> str:
    """採用された修正だけを反映したテキストを組み立てる。採用されていない修正は元のまま。"""
    out = []
    for idx, part in enumerate(parts):
        if part[0] == "equal":
            out.append(part[1])
        else:
            out.append(part[2] if accepted.get(idx, False) else part[1])
    return "".join(out)


def md_escape(text: str) -> str:
    text = text.replace("\n", " / ")
    return re.sub(r"([*_~`\\\[\]])", r"\\\1", text)


SOAP_SECTIONS = ["S(患者の訴え)", "O(所見・検査)"]


def guess_soap_section(item: str, value: str, text: str) -> str:
    """項目がSかOかを、会話のどちらの話者の発言に根拠があるかで推定する。
    項目名と内容の2文字の並びが、患者の発言と医師の発言のどちらに多く含まれるかで判断する。
    (例:「ドキドキする感じ」は患者の発言にある→S、「全体的に腫れている」は医師の発言にある→O)
    """
    patient = "".join(m.group(2) for m in re.finditer(r"(患者)\s*[:：](.*)", text))
    doctor = "".join(m.group(2) for m in re.finditer(r"(医師)\s*[:：](.*)", text))
    chunks = re.findall(r"[\u3040-\u30ff\u4e00-\u9fffA-Za-z0-9]+", f"{item} {value}")
    bigrams = {c[i : i + 2] for c in chunks for i in range(max(1, len(c) - 1))}
    p_score = sum(b in patient for b in bigrams)
    d_score = sum(b in doctor for b in bigrams)
    return SOAP_SECTIONS[1] if d_score > p_score else SOAP_SECTIONS[0]


def build_chart_draft(findings: list) -> str:
    """医師が確認した所見だけから、SOAP形式のカルテ下書きを組み立てる。
    S・Oは確認済みの項目を要約として並べる(新たにLLMで要約し直さないので、
    確認していない言い換えや推測は入らない)。A(評価)とP(計画)は医師が書く。
    """

    def line(f):
        lat = f["laterality"]
        lat_txt = "" if lat in ("なし(左右関係なし)", "不明") else f"({lat})"
        return f"・{f['item']}{lat_txt}: {f['value']}"

    s_items = [line(f) for f in findings if f["section"] == SOAP_SECTIONS[0]]
    o_items = [line(f) for f in findings if f["section"] == SOAP_SECTIONS[1]]
    out = ["【S】"] + (s_items or ["・(なし)"])
    out += ["", "【O】"] + (o_items or ["・(なし)"])
    out += ["", "【A】", "(医師が記入)", "", "【P】", "(医師が記入)"]
    return "\n".join(out)


# ---- ⑧ 鑑別診断の参考(初期値は gpt-oss:20b。NEJM症例の比較で最も成績がよかった) ----

# 学習データと同じシステムプロンプト・入力形式にする(変えると学習の効果が出にくくなる)
DDX_SYSTEM_PROMPT = "あなたは医師を支援する医療AIです。病歴を読み、鑑別診断を挙げ、検証的推論を行い最終診断を考えてください。"
DDX_SECTIONS = ["問題表現", "鑑別診断", "検証的推論", "最終診断"]
# NEJMでファインチューニングしたモデルは学習で見出しの形を覚えているが、汎用のモデル(gpt-oss など)は
# 指示しないと見出しを付けないので、画面で各部分を読み取れるよう形式を指定する
DDX_FORMAT_INSTRUCTION = """
日本語で、次の4つの見出しを付けて答えてください。
## 問題表現
(患者の要点を1〜2文で)
## 鑑別診断
(可能性が高い順に番号付きで最大5つ。それぞれ根拠となる所見を添える)
## 検証的推論
(上位の候補について、合う所見・合わない所見と、次に行う検査)
## 最終診断
(最も可能性が高い診断名を1つだけ)
病歴に書かれていない検査値や所見を作らないでください。"""
# gpt-oss など考える型のモデルは、考える分も出力の上限に含まれるので大きめにする
DDX_MAX_TOKENS = 8192
DDX_NUM_CTX = 16384


def ddx_system_prompt(model_name: str) -> str:
    if "nejm" in model_name.lower():
        return DDX_SYSTEM_PROMPT  # 学習データと同じ指示文のまま使う
    return DDX_SYSTEM_PROMPT + DDX_FORMAT_INSTRUCTION


def build_history_text(findings: list, patient_info: str) -> str:
    """医師が確認した所見だけから、モデルに渡す病歴文を組み立てる(会話の全文は渡さない)。"""

    def phrase(f):
        lat = f["laterality"]
        lat_txt = "" if lat in ("なし(左右関係なし)", "不明") else f"({lat})"
        return f"{f['item']}{lat_txt}: {f['value']}"

    s_items = [phrase(f) for f in findings if f["section"] == SOAP_SECTIONS[0]]
    o_items = [phrase(f) for f in findings if f["section"] == SOAP_SECTIONS[1]]
    parts = [patient_info.strip().rstrip("。")] if patient_info.strip() else []
    if s_items:
        parts.append("訴え・病歴: " + "、".join(s_items))
    if o_items:
        parts.append("診察・検査所見: " + "、".join(o_items))
    return "。".join(parts) + "。" if parts else ""


def _heading_of(line: str) -> str:
    """行が「## 鑑別診断」「**最終診断:**」「'検証的推論':」のような見出しなら、その名前を返す。"""
    head = re.sub(r"^[\s#*'\"\-・>【\[]*(?:[0-9０-９]+[.．)）]\s*)?[\s*'\"【]*", "", line)
    for name in DDX_SECTIONS:
        if head.startswith(name) and re.match(rf"{name}[^。、]{{0,12}}?([\s*'\"】:：]|$)", head):
            return name
    return ""


def parse_ddx_output(output: str) -> dict:
    """モデルの出力を、問題表現・鑑別診断・検証的推論・最終診断の各部分に分ける。
    見出しが見つからない部分は空文字にする(UIでは出力全文を見られるようにする)。
    """
    sections = {name: [] for name in DDX_SECTIONS}
    current = None
    for line in output.splitlines():
        name = _heading_of(line)
        if name:
            current = name
            sections[current] = []  # 同じ見出しが2回出たら後の方を使う(前置きの「最終診断を考えるための病歴:」等を避ける)
            rest = re.sub(rf"^.*?{name}[^:：]{{0,12}}[:：]?[\s*'\"】]*", "", line, count=1).strip(" *'\"")
            if rest:
                sections[current].append(rest)
        elif current:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def find_unsupported_terms(output: str, history: str) -> list:
    """出力に出てくる数値・英字の検査名などのうち、渡した病歴に無いものを返す。
    モデルが病歴に無い検査値や所見を「根拠」として作り出していないかを医師が確認するため。
    (追加検査の提案として挙げている場合もあるので、誤りとは限らない)
    """
    hist = history.replace(" ", "").lower()
    tokens = re.findall(r"[0-9０-９]+(?:[.．][0-9０-９]+)?\s*(?:%|％|mg/dL|g/dL|mmHg|/分|℃|mEq/L|U/L|IU/mL|ng/dL|pg/mL|μg/dL)?|[A-Za-z][A-Za-z0-9\-]{1,}", output)
    found = []
    for t in tokens:
        t = t.strip()
        key = t.replace(" ", "").lower()
        if len(key) < 2 and not key.isdigit():
            continue
        if re.fullmatch(r"[0-9０-９]", key):
            continue  # 箇条書きの番号などの1桁の数字は対象にしない
        if key not in hist and t not in found:
            found.append(t)
    return found


def findings_not_mentioned(findings: list, output: str) -> list:
    """確認済みの所見のうち、モデルの出力で触れられていないもの(見落とされた可能性)を返す。"""
    missed = []
    for f in findings:
        word = re.sub(r"[\s(（].*$", "", f["item"])
        bigrams = {word[i : i + 2] for i in range(max(1, len(word) - 1))}
        if bigrams and sum(b in output for b in bigrams) < max(1, len(bigrams) // 2):
            missed.append(f["item"])
    return missed


def adopt_background_findings(job: dict) -> None:
    """裏で終わった抽出結果を⑤の結果として使う(チェック欄は新しい結果用に作り直す)。"""
    st.session_state.findings = job["future"].result()
    st.session_state.findings_source = job["source"]
    st.session_state.findings_seconds = job.get("seconds", 0)
    st.session_state.findings_stats = job.get("stats", [])
    st.session_state.findings_run = st.session_state.get("findings_run", 0) + 1
    st.session_state.pop("bg_findings", None)


def background_findings_status(job: dict) -> None:
    done_n, total_n = job["progress"]
    blocks = f"{done_n}/{total_n} ブロック完了・" if total_n else ""
    st.info(
        f"⏳ 裏で所見を抽出しています({blocks}{time.time() - job['start']:.0f}秒経過)。"
        "③の採用・却下や④を見ている間に進みます。終わるとここに結果が出ます。"
    )


def show_background_findings(reviewed_text: str) -> None:
    """⑤の欄で、裏の抽出の進み具合を表示し、終わっていれば結果を取り込む。"""
    job = st.session_state.get("bg_findings")
    if not job:
        return
    future = job["future"]
    if future.done():
        if future.exception() is not None:
            st.error(f"裏での所見抽出に失敗しました({future.exception()})。「重要所見を抽出する」で実行し直してください。")
            st.session_state.pop("bg_findings", None)
            return
        adopt_background_findings(job)
        return
    if hasattr(st, "fragment"):
        # この部分だけ数秒ごとに描き直して進み具合を更新し、終わったら画面全体を更新して結果を出す
        @st.fragment(run_every=3)
        def live_status():
            current = st.session_state.get("bg_findings")
            if not current or current["future"].done():
                st.rerun()
            background_findings_status(current)

        live_status()
    else:
        background_findings_status(job)
        st.button("進み具合を更新")


def show_triage(history, llm_backend, api_key, local_model_path, backend_ready):
    """⑧の続き: 危険な兆候(キーワード・LLMを使わない)と、振り分け係による緊急度・診療科。
    小型モデルでは鑑別の議論(専門医係・反論係・まとめ係)をしても正答率が上がらなかったので、
    診断能力に頼らないこの2つに絞っている。"""
    st.markdown("#### 危険な兆候と振り分け")

    # キーワードの確認はLLMを使わず一瞬で終わるので、病歴の欄が変わるたびに常に表示する
    rule_flags = ddx_agents.rule_red_flags(history)
    if rule_flags:
        st.error("⚠ 危険な兆候の可能性(キーワードで検出・誤検出もあり): " + "、".join(rule_flags))
    elif history.strip():
        st.caption("キーワードによる確認では、危険な兆候は見つかりませんでした(見落としがないとは限りません)。")

    st.caption(
        f"振り分け係として {local_model_path or llm_backend} が、緊急度と関係する診療科を判断します(LLMを1回呼びます)。"
    )
    if st.button("緊急度と診療科を判断する"):
        if not history.strip():
            st.error("病歴が空です。⑤で所見を確認するか、上の欄に入力してください。")
            return
        if not backend_ready:
            st.error("LLMの設定(サイドバー)を確認してください。")
            return
        if llm_backend == "ローカル(Ollama・Mac向け)":
            unload_all_ollama(keep=local_model_path)  # ⑧の単独モデルなどが残っているとメモリ不足で遅くなる

        def llm(prompt, system):
            if llm_backend == "ローカル(Ollama・Mac向け)":
                return generate_with_ollama(prompt, local_model_path, system=system, max_tokens=512)
            return run_llm(f"{system}\n\n{prompt}", llm_backend, api_key, local_model_path)

        start = time.time()
        with st.spinner("振り分け係が判断しています..."):
            try:
                st.session_state.triage_result = ddx_agents.run_triage(history, llm)
                st.session_state.triage_history = history
                st.session_state.triage_seconds = time.time() - start
            except Exception as e:
                st.error(f"判断の途中でエラーになりました({e})。Ollamaが起動しているか確認してください。")

    result = st.session_state.get("triage_result")
    if not result:
        return
    if st.session_state.get("triage_history", "") != history:
        st.caption("⚠️ 病歴の欄が、この判断をしたときから変わっています。もう一度ボタンを押してください。")
    triage = result["triage"]
    st.markdown(
        f"**緊急度**: **{triage['urgency'] or '読み取れず'}** / "
        f"**診療科**: {'、'.join(triage['departments']) or '読み取れず'} / "
        f"**LLMが挙げた危険な兆候**: {md_escape('、'.join(triage['flags'])) or 'なし'}"
    )
    if triage["reason"]:
        st.caption(f"理由: {md_escape(triage['reason'])}")
    with st.expander("振り分け係の出力全文"):
        st.text(result["triage_raw"])
    if "triage_seconds" in st.session_state:
        st.caption(f"判断にかかった時間: {st.session_state.triage_seconds:.0f}秒")


# ---------------- UI ----------------

st.title("🩺 診察音声 → カルテ下書き プロトタイプ")
st.caption("AIの出力をそのまま信じず、怪しい箇所は音声に戻って確認する、という設計の検証用プロトタイプです。")

# Dolphin のカルテ画面から「診察音声からSOAP」で開かれたときは ?pid=<患者ID> が付いている
dolphin_pid = st.query_params.get("pid", "")
if dolphin_pid and not dolphin_link.valid_pid(dolphin_pid):
    st.error(f"URL の患者IDの形式が正しくありません: {dolphin_pid}")
    dolphin_pid = ""
if dolphin_pid:
    st.info(f"🏥 Dolphin の患者 {dolphin_pid} のカルテから開きました。⑦で作った下書きを、この患者のカルテに送れます。")

with st.sidebar:
    st.header("設定")
    whisper_engine = st.radio(
        "音声認識エンジン",
        ["openai-whisper", "mlx-whisper", "kotoba-whisper(日本語特化)", OPENAI_ASR_ENGINE, AMIVOICE_ENGINE],
        # 初期選択は AmiVoice(会話_医療)。医学用語の認識がWhisperより大幅に良く(8録音で189/204 vs 162/204)、
        # 区間ごとの時刻・信頼度が返り、国内サーバー・ログ保存なしで送れるため。
        # 用語の認識だけなら gpt-transcribe が最も良かった(199/204)が、時刻が概算で音声がOpenAIに送られる
        index=4,
        help="Mac(Apple Silicon)では mlx-whisper の方が大幅に速く動きます。"
        "kotoba-whisper は日本語の音声で学習し直したモデルで、日本語の誤変換が減る可能性があります"
        "(要 `pip install transformers torch`)。同じ音声で切り替えて①を実行すると比較できます。"
        "gpt-transcribe は音声をOpenAIのサーバーに送ります(テスト用の録音のみに使ってください)。"
        "AmiVoice は音声をアドバンスト・メディア(国内)のサーバーに送ります。",
    )
    asr_api_key = ""
    amivoice_nolog = True
    if whisper_engine == AMIVOICE_ENGINE:
        import amivoice_asr

        model_size = st.selectbox(
            "AmiVoiceのエンジン",
            list(amivoice_asr.ENGINES),
            format_func=lambda e: f"{amivoice_asr.ENGINES[e]}({e})",
            help="会話_医療 は医療の会話向け、会話_汎用 は一般の会話向けです。",
        )
        asr_api_key = st.text_input(
            "AmiVoice APIキー",
            type="password",
            help="空欄なら環境変数 AMIVOICE_API_KEY を使います。",
        )
        amivoice_nolog = st.checkbox(
            "ログ保存なしで送る",
            value=True,
            help="オンにすると、送った音声と結果がAmiVoice側に保存されません(料金が異なる場合があります)。",
        )
        st.warning("音声がAmiVoiceのサーバーに送られます。実在する患者の録音に使う前に、契約・同意の扱いを確認してください。")
    elif whisper_engine == OPENAI_ASR_ENGINE:
        model_size = st.selectbox("OpenAIの音声認識モデル", ["gpt-transcribe", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"])
        asr_api_key = st.text_input(
            "OpenAI APIキー(文字起こし用)",
            type="password",
            help="空欄なら環境変数 OPENAI_API_KEY を使います。",
        )
        st.warning("音声がOpenAIのサーバーに送られます。実在する患者の録音には使わないでください。")
        st.caption("※ このAPIは区間ごとの時刻・信頼度を返しません。セグメントの時刻は文字数から見積もった概算です。")
    elif whisper_engine == "kotoba-whisper(日本語特化)":
        model_size = st.text_input(
            "kotoba-whisperのモデル",
            KOTOBA_DEFAULT_MODEL,
            help="Hugging Faceのモデル名。初回は自動でダウンロードされます(約1.5GB)。",
        )
        st.caption("※ このエンジンは医学用語ヒントを使いません。用語の補正は①-2の音照合で行います。")
    else:
        whisper_sizes = ["medium", "large-v3", "large-v3-turbo"] if whisper_engine == "mlx-whisper" else ["medium", "large-v3"]
        model_size = st.selectbox("Whisperモデルサイズ", whisper_sizes, index=len(whisper_sizes) - 1)
    medical_terms = st.text_area(
        "医学用語ヒント(initial_prompt用)",
        "呂律、構音障害、顔面神経麻痺、心房細動、不整脈、脂質異常症、浸潤影、湿性ラ音",
        height=100,
    )
    # 「誤→正」の行がヒント欄に入っていると、誤った語(「腸鳴に低下」等)がWhisperへのヒントになり、
    # かえってその誤変換を誘発しうる。ヒントからは除外し、辞書欄に移すよう促す。
    misplaced = [line for line in medical_terms.splitlines() if re.search(r"→|->|=>", line)]
    if misplaced:
        st.warning(
            "医学用語ヒントに「誤→正」の行があります。これらはヒントとしては使わずに除外しました。"
            "下の「誤変換辞書」に移してください: " + " / ".join(misplaced)
        )
        medical_terms = "\n".join(line for line in medical_terms.splitlines() if line not in misplaced)
    correction_dict_raw = st.text_area(
        "誤変換辞書(誤→正 を1行に1つ)",
        "有利T4→遊離T4\n有利T3→遊離T3",
        height=100,
        help="よく起きる音声認識の誤りを登録しておくと、②の前に機械的に置き換えます。"
        "LLMより確実で、登録した以外の変更はしません。",
    )
    term_files = list_term_files()
    selected_term_files = st.multiselect(
        "音照合に使う診療科の用語リスト",
        term_files,
        default=[f for f in term_files if "内科一般" in f],
        help="文字起こしの中で、読みがこれらの語に近いのに表記が違う箇所を修正候補として出します"
        "(例:「有利T4」→「遊離T4」)。リストは medical_scribe/term_lists/ のtxtファイルで、"
        "1行1語で編集・追加できます(新しいファイルを置けば選択肢に増えます)。",
    )
    sound_terms_raw = st.text_area(
        "追加の用語(自分用・任意)",
        "" if term_files else DEFAULT_SOUND_TERMS,
        height=80,
        help="リストに無い用語をここに足せます(空白・読点・改行区切り)。医学用語ヒントの語も自動で含めます。",
    )
    sound_terms_file = st.file_uploader(
        "用語リストのファイル(任意・1行1語のtxt、または1列目が用語のcsv)", type=["txt", "csv"]
    )
    st.divider()
    llm_backend = st.radio(
        "②③④⑤で使うLLM",
        ["OpenAI API (GPT-4o)", "ローカル(Swallow)", "ローカル(Ollama・Mac向け)"],
        # 患者データが外部に送られないよう、初期選択は必ずローカルにする。
        # Apple Silicon の Mac では Ollama、それ以外(Colab等)では transformers の Swallow。
        index=2 if IS_APPLE_SILICON else 1,
        help="実在する患者データを扱う場合は越境移転の問題を避けるため、ローカルのいずれかを推奨します。"
        "Macでは「ローカル(Ollama・Mac向け)」を使ってください。",
    )
    api_key = ""
    local_model_path = ""
    if llm_backend == "OpenAI API (GPT-4o)":
        api_key = st.text_input("OpenAI APIキー", type="password")
    elif llm_backend == "ローカル(Ollama・Mac向け)":
        local_model_path = st.text_input(
            "Ollamaのモデル名",
            "gpt-oss:20b",
            help="`ollama list` で表示される名前。初期値は gpt-oss:20b(`ollama pull gpt-oss:20b` で入手、約13GB)。"
            "64GBのMacでの比較で、③の補正が最も正確(qwen3:8b・14bより誤った修正が少ない)で、書き出しも最速だった。"
            "考える量は最小(low)にしています。16GBのMacでは qwen3:8b と入力してください"
            "(Qwen3は②〜⑤では考える機能を切って速く動かします)。",
        )
        st.caption("⚠️ 事前にOllamaを起動しておいてください。16GBのMacでは qwen3:8b を使い、他のアプリを閉じておくと安定します。")
    else:
        local_model_path = st.text_input(
            "Swallowモデルのパス",
            "tokyotech-llm/Llama-3.1-Swallow-8B-Instruct-v0.5",
            help="ファインチューニング前のベースInstructモデルを推奨(汎用的な補正・抽出タスクのため)。",
        )
        st.caption("⚠️ 初回実行時はモデルのダウンロード・読み込みに時間がかかります。GPUのメモリ使用量にも注意してください。")
    ddx_model = st.text_input(
        "⑧ 鑑別診断の参考に使うモデル(Ollama)",
        "gpt-oss:20b",
        help="`ollama list` で表示される名前。NEJM症例の比較では gpt-oss:20b > medgemma:27b > qwen3:14b の順に"
        "成績がよかったので、gpt-oss:20b を初期値にしています(64GBのMac向け)。16GBのMacでは swallow-8b-nejm を指定してください。"
        "患者データを外に出さないため、⑧はMac上のOllamaでだけ動かします。",
    )
    st.divider()
    auto_findings = st.checkbox(
        "③の後で⑤の所見抽出を自動で始める",
        value=True,
        help="③をスキップした時点、または③のLLM補正が終わった時点で、⑤の抽出を裏で始めます。"
        "③の採用・却下や④を見ている間に進むので、⑤で待つ時間が減ります。"
        "③で修正を採用した場合などは、⑤で抽出し直せます。",
    )
    save_review_log = st.checkbox(
        "確認記録を残す",
        value=True,
        help="「カルテ下書きを作成する」を押したときに、①-2・③・④の候補を採用したか却下したか、"
        "⑤⑥でどう直したかを medical_scribe/review_logs/ にJSONで保存します(Macの外には送りません)。"
        "集計は eval/review_stats.py で行い、①-2の除外語や照合の規則を直す材料にします。"
        "会話の内容が含まれるので、不要になったら削除してください。",
    )
    enable_diarization = st.checkbox("話者分離を行う(医師/患者の区別)")
    hf_token = st.text_input("Hugging Face トークン(話者分離用)", type="password") if enable_diarization else None

uploaded_file = st.file_uploader("診察音声をアップロード", type=["mp3", "wav", "m4a"])

if uploaded_file:
    suffix = "." + uploaded_file.name.split(".")[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        audio_path = tmp.name

    if "play_start" not in st.session_state:
        st.session_state.play_start = 0

    if st.button("① 文字起こしを実行", type="primary"):
        unload_all_ollama()
        with st.spinner(f"{whisper_engine}で文字起こし中...(初回はモデルのダウンロードに時間がかかります)"):
            st.session_state.result = transcribe(
                audio_path,
                medical_terms,
                model_size,
                whisper_engine,
                # AmiVoiceのときにOpenAIのキーを送ってしまわないよう、LLM用のキーで補うのはOpenAIのときだけ
                asr_api_key if whisper_engine == AMIVOICE_ENGINE else (asr_api_key or api_key),
                amivoice_nolog,
            )
        # 確認記録はこの文字起こし1回につき1ファイル(ファイル名に録音の名前は使わない)
        st.session_state.review_session = review_log.new_session_id(review_log.audio_id(uploaded_file.getvalue()))
        st.session_state.review_asr = {"engine": whisper_engine, "model": model_size, "hint": medical_terms}
        if whisper_engine == "kotoba-whisper(日本語特化)":
            # 文字起こし用のモデルをメモリから外し、②以降のSwallowに空ける(16GBのMac向け)
            load_kotoba_pipeline.clear()
            import gc

            gc.collect()
            try:
                import torch

                if torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
        elif whisper_engine == "mlx-whisper":
            release_mlx_whisper()
        st.session_state.pop("corrected", None)
        st.session_state.pop("speaker_turns", None)
        st.session_state.pop("speaker_labeled_text_box", None)
        st.session_state.pop("chart_draft", None)
        st.session_state.pop("bg_findings", None)
        st.session_state.pop("review_log_path", None)

        if enable_diarization:
            if not hf_token:
                st.error("話者分離にはHugging Faceトークンが必要です。サイドバーに入力してください。")
            else:
                with st.spinner("話者分離を実行中...(初回はモデルのダウンロードで時間がかかります)"):
                    st.session_state.speaker_turns = diarize(audio_path, hf_token)

    if "result" in st.session_state:
        result = st.session_state.result
        segments = result["segments"]

        if "speaker_turns" in st.session_state:
            segments = assign_speakers(segments, st.session_state.speaker_turns)

        st.subheader("🔊 音声プレイヤー")
        st.audio(uploaded_file, start_time=int(st.session_state.play_start))
        st.caption("下のセグメント一覧の「▶ ここから再生」を押すと、該当箇所からここで再生されます。")

        st.subheader("📝 セグメント別 文字起こし(信頼度付き)")
        if "speaker_turns" not in st.session_state and enable_diarization:
            st.caption("※ 話者分離の結果がありません。①のボタンをもう一度押して実行してください。")
        for i, seg in enumerate(segments):
            badge = confidence_badge(seg.get("avg_logprob"))
            speaker_html = speaker_badge(seg["speaker"]) + "&nbsp;&nbsp;" if "speaker" in seg else ""
            col1, col2 = st.columns([9, 1])
            with col1:
                st.markdown(
                    f"{speaker_html}{badge}&nbsp;&nbsp;`{'約' if seg.get('approx_time') else ''}{seg['start']:.1f}s - {seg['end']:.1f}s`&nbsp;&nbsp;{seg['text']}",
                    unsafe_allow_html=True,
                )
            with col2:
                if st.button("▶ 再生", key=f"play_{i}"):
                    st.session_state.play_start = int(seg["start"])
                    st.rerun()

        correction_rules = parse_correction_dict(correction_dict_raw)
        dict_applied = {}
        dict_segments = [
            {**seg, "text": apply_correction_dict(seg["text"], correction_rules, dict_applied)} for seg in segments
        ]

        st.divider()
        st.subheader("①-2 用語の音照合")
        st.caption(
            "読みが医学用語リストの語に近いのに、表記が違う箇所を修正候補として出します。"
            "チェックを入れたものだけが②以降に反映されます。"
        )
        sound_terms = parse_term_list(sound_terms_raw) + parse_term_list(medical_terms)
        # 専門の診療科の語を先に、語数の多い内科一般を最後に並べる(③④で読みの近い語が上限を超えたときに
        # 専門の語が優先されるように。①-2の音照合は全部の語を使うので順番は関係ない)
        for name in sorted(selected_term_files, key=lambda n: "内科一般" in n):
            sound_terms += load_term_file(name)
        if sound_terms_file is not None:
            content = sound_terms_file.getvalue().decode("utf-8", errors="ignore")
            for line in content.splitlines():
                first = line.split(",")[0].strip().strip('"')
                if first:
                    sound_terms.append(first)
        sound_terms = tuple(dict.fromkeys(sound_terms))
        try:
            entries, index = build_sound_index(sound_terms)
            # 除外語(会話によく出る一般語)は、置き換え候補の元の語として扱わない
            term_set = set(sound_terms) | sound_match.stop_words()
            seg_matches = [find_sound_alike(seg["text"], entries, index, term_set) for seg in dict_segments]
        except ImportError:
            st.warning("音照合には pykakasi が必要です: `pip install pykakasi`")
            seg_matches = [[] for _ in dict_segments]

        pairs = {}
        for seg, matches in zip(dict_segments, seg_matches):
            for start, end, surface, term, ratio in matches:
                p = pairs.setdefault((surface, term), {"ratio": ratio, "count": 0, "context": ""})
                p["count"] += 1
                if not p["context"]:
                    p["context"] = (seg["text"][max(0, start - 8) : start], seg["text"][end : end + 8])

        with st.expander("音照合の診断情報(うまく候補が出ないとき用)"):
            try:
                import importlib.metadata as _md

                kakasi_ver = _md.version("pykakasi")
            except Exception:
                kakasi_ver = "不明"
            st.write(f"pykakasi: {kakasi_ver} / 用語数: {len(sound_terms)} / 索引に入った用語: {len(entries) if 'entries' in dir() else 0}")
            st.write(f"セグメント数: {len(dict_segments)} / 候補(重複込み): {sum(len(m) for m in seg_matches)}")
            if dict_segments:
                sample = dict_segments[0]["text"][:40]
                try:
                    st.write(f"1番目のセグメント: {sample}")
                    st.write("読み: " + " ".join(f"{o}({h})" for o, h in to_reading_tokens(sample)))
                except ImportError:
                    st.write("pykakasi が読み込めません")

        sound_key = abs(hash(result["text"])) % 10**8
        accepted_pairs = set()
        pair_list = []
        if not pairs:
            st.info("用語リストと音が近い表記ゆれは見つかりませんでした。")
        else:
            pair_list = sorted(pairs.items(), key=lambda kv: -kv[1]["ratio"])
            if st.button("すべて採用", key="sound_accept_all"):
                for i in range(len(pair_list)):
                    st.session_state[f"snd_{sound_key}_{i}"] = True
            for i, ((surface, term), info) in enumerate(pair_list):
                before, after = info["context"]
                label = (
                    f"…{md_escape(before)} :red[~~{md_escape(surface)}~~] → :green[**{md_escape(term)}**] "
                    f"{md_escape(after)}… (類似度 {info['ratio']:.2f}・{info['count']}箇所)"
                )
                if st.checkbox(label, key=f"snd_{sound_key}_{i}"):
                    accepted_pairs.add((surface, term))
            st.caption(f"採用 {len(accepted_pairs)} 件 / 全 {len(pair_list)} 件")

        sound_log = [
            {
                "surface": surface,
                "term": term,
                "ratio": round(info["ratio"], 3),
                "count": info["count"],
                "before": info["context"][0],
                "after": info["context"][1],
                "accepted": (surface, term) in accepted_pairs,
            }
            for (surface, term), info in pair_list
        ]
        dict_segments = [
            {**seg, "text": apply_sound_replacements(seg["text"], matches, accepted_pairs)}
            for seg, matches in zip(dict_segments, seg_matches)
        ]
        raw_text = "".join(seg["text"] for seg in dict_segments)
        backend_ready = bool(api_key) if llm_backend == "OpenAI API (GPT-4o)" else bool(local_model_path)
        backend_error = (
            "サイドバーにOpenAI APIキーを入力してください。"
            if llm_backend == "OpenAI API (GPT-4o)"
            else "サイドバーにSwallowモデルのパス(Ollamaの場合はモデル名)を入力してください。"
        )

        st.divider()
        st.subheader("② 話者推定(テキストベース)")
        st.caption(
            "音声の話者分離(pyannote)を使わず、発言内容の文脈だけから医師/患者を推測します。"
            "質問・所見の提示(医師)と症状の訴え(患者)というパターンの違いを手がかりにします。"
        )

        if st.button("話者を推定する"):
            if not backend_ready:
                st.error(backend_error)
            else:
                with st.spinner("話者を推定中..."):
                    st.session_state.speaker_labeled_text_box = infer_speakers_from_text(
                        dict_segments, llm_backend, api_key, local_model_path
                    )
                cancel_background_findings()  # 話者が変わったので、前の文章での抽出は使わない

        if dict_applied:
            st.caption(
                "📖 誤変換辞書で置き換えた箇所: "
                + "、".join(f"{k}({n}箇所)" for k, n in dict_applied.items())
            )

        if "speaker_labeled_text_box" in st.session_state:
            st.text_area(
                "話者推定付きの会話(必要なら手動で修正してください。修正内容は③以降に使われます)",
                height=200,
                key="speaker_labeled_text_box",
            )

        text_for_correction = st.session_state.get("speaker_labeled_text_box", raw_text)

        st.divider()
        st.subheader("③ LLMによる文脈補正")

        st.caption(
            "①-2の音照合で直しきれなかった誤変換をLLMに探させます。"
            "時間がかかるので、①-2で十分直っている場合はスキップできます。"
        )
        if st.button("③をスキップ(LLM補正なしで④へ進む)"):
            st.session_state.corrected = text_for_correction
            st.session_state.correction_base = text_for_correction
            st.session_state.correction_run = st.session_state.get("correction_run", 0) + 1
            if auto_findings and backend_ready:
                cancel_background_findings()
                st.session_state.bg_findings = start_background_findings(
                    text_for_correction, llm_backend, api_key, local_model_path
                )
        if st.button("LLMで補正を実行"):
            if not backend_ready:
                st.error(backend_error)
            else:
                cancel_background_findings()  # ③と⑤が同時に同じモデルを使うと、どちらも遅くなる
                with st.spinner("補正中..."):
                    bar = st.progress(0.0, text="補正中...")
                    st.session_state.corrected = correct_with_llm(
                        text_for_correction,
                        llm_backend,
                        api_key,
                        local_model_path,
                        medical_terms,
                        progress=lambda i, n: bar.progress(i / n, text=f"補正中...({i}/{n} ブロック完了)"),
                        candidate_terms=sound_terms,
                    )
                    bar.empty()
                    st.session_state.correction_base = text_for_correction
                    # 新しい補正結果では採用・却下のチェックをやり直す
                    st.session_state.correction_run = st.session_state.get("correction_run", 0) + 1
                if auto_findings:
                    # 採用・却下を選んでいる間に⑤を進める(修正を採用した場合は⑤で抽出し直せる)
                    st.session_state.bg_findings = start_background_findings(
                        text_for_correction, llm_backend, api_key, local_model_path
                    )

        if "corrected" in st.session_state:
            st.markdown(
                "**差分ハイライト** (~~取り消し線~~=LLMが削除・置換した元の文字) "
                "(🟨 黄色=既存箇所の修正　🟥 赤=生の音声認識結果には無かった、LLMが新たに補った可能性のある箇所)"
            )
            html = highlight_diff_html(
                st.session_state.get("correction_base", text_for_correction), st.session_state.corrected
            )
            st.markdown(
                f"<div style='border:1px solid #ddd; padding:12px; border-radius:6px; line-height:1.8;'>{html}</div>",
                unsafe_allow_html=True,
            )

            st.markdown("**修正の採用・却下**")
            st.caption(
                "LLMの修正は、チェックを入れたものだけが反映されます(初期状態はすべて却下=元のまま)。"
                "句読点だけの変更は自動で採用しています。"
            )
            base_text = st.session_state.get("correction_base", text_for_correction)
            parts = group_changes(base_text, st.session_state.corrected)
            run = st.session_state.get("correction_run", 0)
            change_ids = [i for i, p in enumerate(parts) if p[0] == "change" and not is_punctuation_only(p[1], p[2])]
            punct_ids = [i for i, p in enumerate(parts) if p[0] == "change" and is_punctuation_only(p[1], p[2])]

            if change_ids:
                bcols = st.columns([1, 1, 4])
                if bcols[0].button("すべて採用"):
                    for i in change_ids:
                        st.session_state[f"chg_{run}_{i}"] = True
                if bcols[1].button("すべて却下"):
                    for i in change_ids:
                        st.session_state[f"chg_{run}_{i}"] = False

            accepted = {i: True for i in punct_ids}
            for i in change_ids:
                _, old, new = parts[i]
                before = "".join(p[1] for p in parts[:i])[-12:]
                after = "".join(p[1] for p in parts[i + 1 :])[:12]
                old_md = f":red[~~{md_escape(old)}~~]" if old.strip() else ":gray[(なし)]"
                new_md = f":green[**{md_escape(new)}**]" if new.strip() else ":red[**(削除)**]"
                label = f"…{md_escape(before)} {old_md} → {new_md} {md_escape(after)}…"
                if not new.strip():
                    # 削除は情報の欠落につながる(例:「著明に」が消えて程度が分からなくなる)ため目立たせる
                    label = ":red[**⚠削除(情報が消えます)**] " + label
                accepted[i] = st.checkbox(label, key=f"chg_{run}_{i}")

            if not change_ids:
                st.info("句読点以外の修正はありませんでした。")
            else:
                n_ok = sum(1 for i in change_ids if accepted[i])
                st.caption(f"採用 {n_ok} 件 / 全 {len(change_ids)} 件(句読点のみの変更 {len(punct_ids)} 件は自動採用)")

            reviewed_text = build_reviewed_text(parts, accepted)
            correction_log = [
                {
                    "old": parts[i][1],
                    "new": parts[i][2],
                    "before": "".join(p[1] for p in parts[:i])[-12:],
                    "after": "".join(p[1] for p in parts[i + 1 :])[:12],
                    "accepted": bool(accepted[i]),
                }
                for i in change_ids
            ]

            st.divider()
            st.subheader("④ 不自然な表現のチェック")
            st.caption(
                "信頼度スコアでは検知できない「文法的には自然だが、医学記録としては非定型的な表現」"
                "(例:「右の奥が痛む」等)を、別の視点でLLMにチェックさせます。"
            )

            if st.button("不自然な表現をチェック"):
                if not backend_ready:
                    st.error(backend_error)
                else:
                    with st.spinner("チェック中..."):
                        st.session_state.vague_result = check_vague_terms(
                            reviewed_text, llm_backend, api_key, local_model_path, candidate_terms=sound_terms
                        )
                        st.session_state.vague_source = reviewed_text
                        st.session_state.vague_run = st.session_state.get("vague_run", 0) + 1

            checked_text = reviewed_text  # ④で採用した修正を反映した文章(⑤⑥はこれを使う)
            vague = st.session_state.get("vague_result")
            vague_log = None
            if vague:
                if st.session_state.get("vague_source", "").strip() != reviewed_text.strip():
                    st.caption("⚠️ ③の採用・却下が、このチェックをしたときから変わっています。必要ならもう一度チェックしてください。")
                flags = vague["flags"]
                fixable = [i for i, f in enumerate(flags) if f["suggestion"] and f["count"]]
                others = [i for i, f in enumerate(flags) if i not in fixable]
                vrun = st.session_state.get("vague_run", 0)
                vague_accepted = {}
                if fixable:
                    st.markdown("**修正候補の採用・却下**(チェックを入れたものだけが反映されます。初期状態はすべて却下)")
                    for i in fixable:
                        f = flags[i]
                        times = f"(本文に{f['count']}箇所)" if f["count"] > 1 else ""
                        label = (
                            f":red[~~{md_escape(f['phrase'])}~~] → :green[**{md_escape(f['suggestion'])}**]{times}"
                            + (f"　:gray[{md_escape(f['reason'])}]" if f["reason"] else "")
                        )
                        vague_accepted[i] = st.checkbox(label, key=f"vague_{vrun}_{i}")
                    n_ok = sum(1 for v in vague_accepted.values() if v)
                    st.caption(f"採用 {n_ok} 件 / 候補 {len(fixable)} 件")
                    checked_text = apply_vague_fixes(reviewed_text, flags, vague_accepted)
                if others:
                    st.markdown("**要確認(修正候補なし。⑥で必要なら手で直してください)**")
                    for i in others:
                        f = flags[i]
                        note = "" if f["count"] else "　:gray[(本文中に同じ文字列が見つかりません)]"
                        st.markdown(
                            f"・「{md_escape(f['phrase'])}」"
                            + (f"　:gray[{md_escape(f['reason'])}]" if f["reason"] else "")
                            + note
                        )
                if not flags:
                    if vague["raw"].startswith(NO_FLAG_PHRASE):
                        st.info(vague["raw"])
                    else:
                        # 決めた形で答えなかったときは、出力をそのまま見せる
                        st.warning(vague["raw"])
                vague_log = [
                    {
                        "phrase": f["phrase"],
                        "suggestion": f["suggestion"],
                        "reason": f["reason"],
                        "count": f["count"],
                        "accepted": bool(vague_accepted.get(i, False)) if i in fixable else None,
                    }
                    for i, f in enumerate(flags)
                ]
                with st.expander("④のLLMの出力全文"):
                    st.text(vague["raw"])

            st.divider()
            st.subheader("⑤ 構造化チェックリスト")
            st.caption(
                "側性(右/左)や所見の有無のような、診断に直結する重要事項を自由文から抜き出し、"
                "個別に確認します。「不明」を選択肢として用意することで、自由文要約では防げなかった"
                "推測による埋め合わせ(confabulation)を避けます。"
            )

            show_background_findings(checked_text)

            if st.button("重要所見を抽出する"):
                if not backend_ready:
                    st.error(backend_error)
                else:
                    st.session_state.pop("bg_findings", None)  # 手動で抽出し直したら、裏の結果は使わない
                    if llm_backend == "ローカル(Ollama・Mac向け)":
                        unload_all_ollama(keep=local_model_path)  # ⑧のモデル等が残っているとメモリ不足で遅くなる
                    bar = st.progress(0.0, text="抽出中...")
                    start = time.time()
                    st.session_state.findings = extract_structured_findings(
                        checked_text,
                        llm_backend,
                        api_key,
                        local_model_path,
                        progress=lambda i, n: bar.progress(
                            i / n, text=f"抽出中...({i}/{n} ブロック完了・{time.time() - start:.0f}秒経過)"
                        ),
                    )
                    st.session_state.findings_seconds = time.time() - start
                    st.session_state.findings_stats = collect_ollama_stats(start, threading.get_ident())
                    st.session_state.findings_source = checked_text
                    # 抽出し直したら、前回の入力・チェック状態を引き継がない
                    st.session_state.findings_run = st.session_state.get("findings_run", 0) + 1

            if "findings" in st.session_state:
                if "findings_seconds" in st.session_state:
                    st.caption(
                        f"抽出にかかった時間: {st.session_state.findings_seconds:.0f}秒({local_model_path or llm_backend})　"
                        + describe_ollama_stats(
                            st.session_state.get("findings_stats", []), st.session_state.findings_seconds
                        )
                    )
                if st.session_state.get("findings_source", "").strip() != checked_text.strip():
                    st.warning(
                        "この所見は、③の修正を採用する前の文章から抽出したものです。その後③の修正の採用や②の手直しで"
                        "文章が変わっています。反映させるには「重要所見を抽出する」で抽出し直してください。"
                    )
                if not st.session_state.findings:
                    st.info("抽出できる重要所見が見つかりませんでした。")
                all_confirmed = True
                fr = st.session_state.get("findings_run", 0)
                for i, finding in enumerate(st.session_state.findings):
                    conf_icon = "🟢" if finding.get("confidence") == "high" else "🔴"
                    cols = st.columns([3, 2, 2, 3, 1, 1])
                    excluded = st.session_state.get(f"finding_ex_{fr}_{i}", False)
                    with cols[0]:
                        item_name = finding.get("item", "項目不明")
                        # 印は入力欄の「上」に出す(下に出すと次の項目の印に見えてしまうため)
                        flags = f"項目名 {conf_icon}"
                        if is_paraphrased(item_name, st.session_state.get("findings_source", "")):
                            flags += " :orange[⚠会話に無い語]"
                        st.text_input(
                            flags,
                            item_name,
                            key=f"finding_item_{fr}_{i}",
                            disabled=excluded,
                            help="⚠会話に無い語: LLMが会話中の言葉を別の用語に言い換えた項目名です。意味が合うか確認してください。",
                        )
                    with cols[1]:
                        source = st.session_state.get("findings_source", "")
                        guessed = guess_soap_section(item_name, finding.get("value", ""), source)
                        st.selectbox(
                            "区分",
                            SOAP_SECTIONS,
                            index=SOAP_SECTIONS.index(guessed),
                            key=f"finding_sec_{fr}_{i}",
                            disabled=excluded,
                            help="カルテ下書きのS(患者の訴え)とO(所見・検査)のどちらに入れるか。会話のどちらの発言に根拠があるかで推定しています。",
                        )
                    with cols[2]:
                        laterality = normalize_laterality(finding.get("laterality"))
                        st.selectbox(
                            "側性",
                            LATERALITY_OPTIONS,
                            index=LATERALITY_OPTIONS.index(laterality),
                            key=f"finding_lat_{fr}_{i}",
                            disabled=excluded,
                        )
                    with cols[3]:
                        st.text_input(
                            "内容",
                            finding.get("value", "不明"),
                            key=f"finding_val_{fr}_{i}",
                            disabled=excluded,
                        )
                    with cols[4]:
                        confirmed = st.checkbox("確認済", key=f"finding_ok_{fr}_{i}", disabled=excluded)
                    with cols[5]:
                        st.checkbox("除外", key=f"finding_ex_{fr}_{i}", help="誤って抽出された項目をカルテに含めない")
                    all_confirmed = all_confirmed and (confirmed or excluded)

                if st.session_state.findings and not all_confirmed:
                    st.caption("⚠️ すべての項目に「確認済」か「除外」のチェックが入るまで、下の確定ボタンは有効になりません。")

            st.divider()
            st.subheader("⑥ 最終確認・編集")
            final_text = st.text_area(
                "補正後テキスト(③④で採用した修正のみ反映。確定前に必ず目視確認・編集してください)",
                checked_text,
                height=200,
            )

            findings_confirmed = (
                "findings" not in st.session_state
                or not st.session_state.findings
                or all(
                    st.session_state.get(f"finding_ok_{fr_}_{i}", False)
                    or st.session_state.get(f"finding_ex_{fr_}_{i}", False)
                    for fr_ in [st.session_state.get("findings_run", 0)]
                    for i in range(len(st.session_state.findings))
                )
            )
            if st.button("この内容でカルテ下書きを作成する", disabled=not findings_confirmed, type="primary"):
                fr = st.session_state.get("findings_run", 0)
                confirmed_findings = [
                    {
                        "item": st.session_state.get(f"finding_item_{fr}_{i}", f.get("item", "")),
                        "laterality": st.session_state.get(f"finding_lat_{fr}_{i}", "不明"),
                        "value": st.session_state.get(f"finding_val_{fr}_{i}", f.get("value", "")),
                        "section": st.session_state.get(f"finding_sec_{fr}_{i}", SOAP_SECTIONS[0]),
                    }
                    for i, f in enumerate(st.session_state.get("findings", []))
                    if not st.session_state.get(f"finding_ex_{fr}_{i}", False)
                ]
                st.session_state.chart_draft = build_chart_draft(confirmed_findings)
                st.session_state.confirmed_findings = confirmed_findings
                if save_review_log and "review_session" in st.session_state:
                    extracted = st.session_state.get("findings", [])
                    reviewed = [
                        {
                            "item": st.session_state.get(f"finding_item_{fr}_{i}", f.get("item", "")),
                            "laterality": st.session_state.get(f"finding_lat_{fr}_{i}", "不明"),
                            "value": st.session_state.get(f"finding_val_{fr}_{i}", f.get("value", "")),
                            "section": st.session_state.get(f"finding_sec_{fr}_{i}", SOAP_SECTIONS[0]),
                            "excluded": st.session_state.get(f"finding_ex_{fr}_{i}", False),
                        }
                        for i, f in enumerate(extracted)
                    ]
                    try:
                        st.session_state.review_log_path = review_log.save(
                            st.session_state.review_session,
                            {
                                "asr": st.session_state.get("review_asr", {}),
                                "llm": local_model_path or llm_backend,
                                "term_files": selected_term_files,
                                "asr_text": result["text"],
                                "dict_applied": dict_applied,
                                "sound_match": sound_log,
                                "correction_ran": st.session_state.get("corrected") != st.session_state.get("correction_base"),
                                "correction": correction_log,
                                "vague": vague_log,
                                "findings": review_log.finding_changes(extracted, reviewed),
                                "checked_text": checked_text,
                                "final_text": final_text,
                                "final_edits": review_log.text_edits(checked_text, final_text),
                            },
                        )
                    except OSError as e:
                        st.warning(f"確認記録を保存できませんでした: {e}")
                st.session_state.pop("ddx_output", None)
                st.session_state.pop("ddx_history_box", None)

            if "chart_draft" in st.session_state:
                st.divider()
                st.subheader("⑦ カルテ下書き(SOAP)")
                st.caption(
                    "⑤で確認した所見を、区分(S/O)ごとに要約として並べたものです"
                    "(確認していない言い換えが入らないよう、LLMで要約し直してはいません)。"
                    "A(評価)・P(計画)は医師が記入してください。"
                )
                if st.session_state.get("review_log_path"):
                    st.caption(f"📒 確認記録を保存しました: review_logs/{os.path.basename(st.session_state.review_log_path)}")
                draft = st.text_area("カルテ下書き", st.session_state.chart_draft, height=400)
                st.download_button(
                    "テキストファイルとして保存",
                    draft,
                    file_name="karte_draft.txt",
                    mime="text/plain",
                )

                if dolphin_pid:
                    # Dolphin のカルテに入れるのは、LLM(②〜⑤)が Mac の中で動いたものに限る。
                    # 音声認識は AmiVoice(国内・ログ保存なし)までは許可し、OpenAI に送ったものは不可。
                    used_asr = st.session_state.get("review_asr", {}).get("engine", whisper_engine)
                    blocked = []
                    if used_asr == OPENAI_ASR_ENGINE:
                        blocked.append("音声認識に OpenAI API を使った")
                    if llm_backend == "OpenAI API (GPT-4o)":
                        blocked.append("②〜⑤の LLM に OpenAI API を使っている")
                    if blocked:
                        st.warning(
                            "この下書きは Dolphin に送れません(" + "、".join(blocked) + "ため)。"
                            "実在の患者のカルテには、ローカルの LLM と AmiVoice またはローカルの音声認識で作った下書きだけを送ります。"
                        )
                    elif not dolphin_link.is_configured():
                        st.warning(
                            "Dolphin に送るには、環境変数 DOLPHIN_PASSWORD(Dolphin のログインパスワード)を設定して"
                            "このアプリを起動し直してください。"
                        )
                    elif st.button(f"🏥 Dolphin(患者 {dolphin_pid})に送る", type="primary"):
                        try:
                            dolphin_link.send_soap_draft(dolphin_pid, draft)
                            st.success(
                                "Dolphin に送りました。カルテ画面で「SOAP下書きを取り込む」を押すと、SOA 欄に追記されます。"
                                "(取り込む前にもう一度送ると、新しい下書きに置き換わります)"
                            )
                        except RuntimeError as e:
                            st.error(str(e))
                else:
                    st.caption(
                        "🏥 Dolphin に送るボタンは、Dolphin のカルテ画面の「診察音声からSOAP」から"
                        "このアプリを開いたとき(URL に ?pid=患者ID が付いているとき)に表示されます。"
                    )

                st.divider()
                st.subheader("⑧ 鑑別診断の参考")
                st.warning(
                    "これは診断ではなく、見落としを防ぐための参考情報です。手元で動く中程度の大きさのモデルのため、"
                    "外れることも多く、説明文には医学的な誤りが混じります。"
                    "【A】(評価)は必ず医師ご自身の判断で記入してください(ここから自動では入りません)。"
                )
                confirmed_findings = st.session_state.get("confirmed_findings", [])
                patient_info = st.text_input(
                    "年齢・性別・既往など(任意。会話から抽出していない情報を足せます)",
                    placeholder="例: 34歳女性。既往歴なし",
                    key="ddx_patient_info",
                )
                history = st.text_area(
                    "モデルに渡す病歴(⑤で確認した所見から作成。送る前に編集できます)",
                    build_history_text(confirmed_findings, patient_info),
                    height=150,
                    help="会話の全文ではなく、医師が確認した所見だけを渡します。",
                )
                if st.button("鑑別診断の参考を出す"):
                    if not history.strip():
                        st.error("病歴が空です。⑤で所見を確認するか、上の欄に入力してください。")
                    else:
                        # 16GBのMacで②〜⑤のモデルと同時に載らないよう、先に外しておく
                        if llm_backend == "ローカル(Ollama・Mac向け)" and local_model_path and local_model_path != ddx_model:
                            unload_ollama(local_model_path)
                        with st.spinner(f"{ddx_model}で考えています...(数分かかることがあります)"):
                            try:
                                st.session_state.ddx_output = generate_with_ollama(
                                    f"'病歴': {history}",
                                    ddx_model,
                                    system=ddx_system_prompt(ddx_model),
                                    max_tokens=DDX_MAX_TOKENS,
                                    num_ctx=DDX_NUM_CTX,
                                )
                                st.session_state.ddx_history = history
                            except Exception as e:
                                st.error(
                                    f"{ddx_model}を呼び出せませんでした({e})。Ollamaが起動しているか、"
                                    "サイドバーのモデル名が `ollama list` の表示と同じか確認してください。"
                                )

                if "ddx_output" in st.session_state:
                    output = st.session_state.ddx_output
                    used_history = st.session_state.get("ddx_history", "")
                    parts = parse_ddx_output(output)
                    if used_history != history:
                        st.caption("⚠️ 病歴の欄が、この結果を出したときから変わっています。もう一度ボタンを押してください。")
                    if parts["最終診断"]:
                        st.markdown("**最も可能性が高いとモデルが考えた診断(参考)**")
                        st.info(parts["最終診断"])
                    if parts["鑑別診断"]:
                        st.markdown("**鑑別診断の候補(参考)**")
                        st.markdown(parts["鑑別診断"])
                    if not parts["最終診断"] and not parts["鑑別診断"]:
                        st.caption("出力から鑑別診断・最終診断の見出しを読み取れませんでした。下の全文を見てください。")

                    unsupported = find_unsupported_terms(output, used_history)
                    if unsupported:
                        st.markdown(
                            ":orange[⚠ 病歴に無い数値・検査名]: "
                            + "、".join(md_escape(t) for t in unsupported[:30])
                        )
                        st.caption(
                            "モデルが根拠として作り出した値か、追加検査の提案として挙げたものです。"
                            "根拠として使われていないか、推論の文を確認してください。"
                        )
                    missed = findings_not_mentioned(confirmed_findings, output)
                    if missed:
                        st.markdown(":orange[⚠ 出力で触れられていない確認済み所見]: " + "、".join(md_escape(m) for m in missed))
                        st.caption("これらの所見を考慮していない可能性があります。")

                    with st.expander("推論の説明(誤りが混じるので注意して読んでください)"):
                        if parts["問題表現"]:
                            st.markdown("**問題表現**")
                            st.markdown(parts["問題表現"])
                        if parts["検証的推論"]:
                            st.markdown("**検証的推論**")
                            st.markdown(parts["検証的推論"])
                    with st.expander("モデルの出力全文"):
                        st.text(output)

                show_triage(history, llm_backend, api_key, local_model_path, backend_ready)
else:
    st.info("まずは音声ファイル(mp3/wav/m4a)をアップロードしてください。")
