"""OpenDolphin(電子カルテ)との連携。

Dolphin のカルテ画面の「診察音声からSOAP」ボタンは、このアプリを `?pid=<患者ID>` 付きで開く。
⑦ の「Dolphinに送る」で、SOAP 下書きを Dolphin サーバーに預ける。
医師が Dolphin のカルテ画面で「SOAP下書きを取り込む」を押すと、SOA 欄に追記される(保存は医師が行う)。

接続先とログイン情報は環境変数で指定する(コードやファイルにパスワードを書かないこと):
    DOLPHIN_URL       既定 http://localhost:8080/openDolphin/resources
    DOLPHIN_USER      既定 1.3.6.1.4.1.9414.70.1:admin(施設ID:ユーザーID)
    DOLPHIN_PASSWORD  Dolphin のログインパスワード(必須)
"""

import hashlib
import os
import re
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:8080/openDolphin/resources"
DEFAULT_USER = "1.3.6.1.4.1.9414.70.1:admin"
PID_PATTERN = re.compile(r"^[0-9A-Za-z_-]{1,32}$")


def valid_pid(pid) -> bool:
    return bool(pid) and bool(PID_PATTERN.match(str(pid)))


def is_configured() -> bool:
    return bool(os.environ.get("DOLPHIN_PASSWORD"))


def send_soap_draft(pid: str, text: str, timeout: float = 10.0) -> None:
    """SOAP 下書きを Dolphin サーバーに送る。失敗したら RuntimeError(画面に出せる日本語の説明つき)。"""
    if not valid_pid(pid):
        raise RuntimeError(f"患者IDの形式が正しくありません: {pid!r}")
    password = os.environ.get("DOLPHIN_PASSWORD", "")
    if not password:
        raise RuntimeError("環境変数 DOLPHIN_PASSWORD が設定されていません(Dolphin のログインパスワード)。")
    base = os.environ.get("DOLPHIN_URL", DEFAULT_URL).rstrip("/")
    user = os.environ.get("DOLPHIN_USER", DEFAULT_USER)
    req = urllib.request.Request(
        f"{base}/ai/soapdraft/{pid}",
        data=text.encode("utf-8"),
        method="PUT",
        headers={
            "Content-Type": "text/plain; charset=UTF-8",
            # Dolphin クライアントと同じく、パスワードは MD5 ハッシュで送る
            "userName": user,
            "password": hashlib.md5(password.encode("utf-8")).hexdigest(),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            res.read()
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")[:200]
        if e.code in (401, 403):
            raise RuntimeError("Dolphin にログインできませんでした。DOLPHIN_USER と DOLPHIN_PASSWORD を確認してください。") from e
        raise RuntimeError(f"Dolphin サーバーがエラーを返しました (HTTP {e.code}): {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Dolphin サーバーに接続できませんでした ({base}): {e.reason}") from e
