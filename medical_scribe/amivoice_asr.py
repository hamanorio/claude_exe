"""AmiVoice API(アドバンスト・メディア)で文字起こしする。アプリ(app.py)と評価(eval/eval_asr.py)で共用。

公式ライブラリ amivoice-api-client は Python 3.11 以上が必要で、この環境(3.10)には入らないため、
ライブラリと同じ同期HTTP API(multipart で u=APIキー, d=エンジン, a=音声 を送る)を直接呼ぶ。

- APIキーは環境変数 AMIVOICE_API_KEY から読む(コードやファイルに書かないこと)。
- 初期設定は「ログ保存なし」の接続先(/v1/nolog/)。音声がAmiVoice側に保存されない。
- 同期HTTPは1回16MBまでなので、音声を16kHzモノラルのWAVにし(FLACは受け付けられなかった)、5分ずつに分けて送る。
- Whisperと同じく、区間ごとの時刻と信頼度が返る(単語ごとの starttime/endtime/confidence)。
"""

import json
import math
import os
import re
import secrets
import subprocess
import tempfile
import urllib.request

ENGINES = {
    "-a-medical": "会話_医療",
    "-a-general": "会話_汎用",
}
DEFAULT_ENGINE = "-a-medical"
URL_LOG = "https://acp-api.amivoice.com/v1/recognize"
URL_NOLOG = "https://acp-api.amivoice.com/v1/nolog/recognize"
CHUNK_SECONDS = 300  # 1回に送る長さ(16kHzモノラルWAVで約9.6MB。上限16MBに余裕を持たせる)
MAX_BYTES = 16_777_215
SENTENCE_END = re.compile(r"[。？?！!]$")
GAP_SPLIT_MS = 1500  # 句点が無くても、これ以上の無音があれば区切る


def _ffmpeg_wav(audio_path: str, out_path: str, start: float, length: float) -> None:
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", str(start), "-t", str(length),
           "-i", audio_path, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_path]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError("ffmpegで音声を変換できませんでした: " + proc.stderr.decode("utf-8", "ignore")[-300:])


def _duration(audio_path: str) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", audio_path],
        capture_output=True, text=True,
    )
    try:
        return float(out.stdout.strip())
    except ValueError:
        raise RuntimeError(f"音声の長さを読めませんでした: {audio_path}")


def _recognize(audio: bytes, engine: str, api_key: str, nolog: bool) -> dict:
    if len(audio) > MAX_BYTES:
        raise RuntimeError("AmiVoiceに送る音声が16MBを超えました(CHUNK_SECONDS を短くしてください)")
    boundary = secrets.token_hex(24)
    parts = []
    for name, value in (("u", api_key), ("d", f"grammarFileNames={engine}")):
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="a"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()
    )
    body = b"".join(parts) + audio + f"\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        URL_NOLOG if nolog else URL_LOG,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # HTTP 200 でも code/message があれば認識失敗(公式ライブラリと同じ判定)
    if data.get("code") or data.get("message"):
        raise RuntimeError(f"AmiVoiceの認識に失敗しました: code={data.get('code')} message={data.get('message')}")
    return data


def _tokens_to_segments(tokens: list, offset_s: float) -> list:
    """単語(token)を句点・長い無音で区切ってセグメントにする。時刻は秒、信頼度は avg_logprob 相当に直す。"""
    segments, cur = [], []

    def flush():
        timed = [t for t in cur if t.get("starttime") is not None and t.get("endtime") is not None]
        text = "".join(t.get("written", "") for t in cur).strip()
        if text and timed:
            confs = [t["confidence"] for t in cur if isinstance(t.get("confidence"), (int, float))]
            mean = sum(confs) / len(confs) if confs else None
            segments.append({
                "start": offset_s + timed[0]["starttime"] / 1000,
                "end": offset_s + timed[-1]["endtime"] / 1000,
                "text": text,
                # アプリの信頼度表示(avg_logprob の -0.5 / -1.0 で色分け)に合わせ、
                # AmiVoiceの信頼度(0〜1)の自然対数を入れる。0.61未満で中、0.37未満で低信頼になる
                "avg_logprob": math.log(max(mean, 1e-6)) if mean is not None else None,
                "confidence": mean,
            })
        cur.clear()

    prev_end = None
    for tok in tokens:
        start = tok.get("starttime")
        if cur and prev_end is not None and start is not None and start - prev_end >= GAP_SPLIT_MS:
            flush()
        cur.append(tok)
        if tok.get("endtime") is not None:
            prev_end = tok["endtime"]
        if SENTENCE_END.search(tok.get("written", "")):
            flush()
    flush()
    return segments


def transcribe(audio_path: str, engine: str = DEFAULT_ENGINE, api_key: str = "", nolog: bool = True) -> dict:
    """Whisperと同じ形 {"text", "segments"} で返す。"""
    api_key = api_key or os.environ.get("AMIVOICE_API_KEY", "")
    if not api_key:
        raise RuntimeError("AmiVoiceのAPIキーがありません。環境変数 AMIVOICE_API_KEY を設定してください。")
    total = _duration(audio_path)
    segments = []
    with tempfile.TemporaryDirectory() as tmp:
        start = 0.0
        while start < total:
            piece = os.path.join(tmp, f"piece_{int(start)}.wav")
            _ffmpeg_wav(audio_path, piece, start, CHUNK_SECONDS)
            with open(piece, "rb") as fh:
                data = _recognize(fh.read(), engine, api_key, nolog)
            for utt in data.get("results", []):
                segments.extend(_tokens_to_segments(utt.get("tokens", []), start))
            start += CHUNK_SECONDS
    return {"text": "".join(s["text"] for s in segments), "segments": segments}
