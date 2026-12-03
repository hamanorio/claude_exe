"""ホームページ（My Home）のブログ記事・プロジェクトについて答えるエージェント。

Supabase から記事を読む道具（ツール）を Claude に渡し、Claude が自分で
「一覧を見る → 探す → 本文を読む」を選びながら質問に答えます。
読むだけで、データを書き換える道具はありません。

使い方:
    python agent.py                      # 対話モード（終了は exit）
    python agent.py "最新の記事を要約して"  # 1回だけ質問
"""

import os
import re
import sys

import anthropic
import httpx

# ---------------------------------------------------------------------------
# 設定（ホームページの js/supabase.js と同じ、公開用の読み取り専用キー）
# ---------------------------------------------------------------------------
SUPABASE_URL = os.environ.get("SUPABASE_URL", "https://fqzkososytnhtgiwzygx.supabase.co")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "sb_publishable_EQK-g-JxrKvxuv7cHh0lUw_e49UicoR")
SITE_URL = "https://hamanorio.github.io/claude_exe/Claude_Code/myhome"
IMAGE_BUCKET = "0505"

MODEL = "claude-opus-5-5"
MAX_TOOL_ROUNDS = 15  # 道具を使う回数の上限（無限ループ防止）

SYSTEM_PROMPT = f"""あなたは個人サイト「My Home」のブログとプロジェクトについて質問に答えるアシスタントです。

- 記事やプロジェクトの内容は、必ず道具（ツール）で Supabase から読んでから答えてください。読んでいないことを推測で書かないでください。
- 該当する記事が見つからないときは、見つからなかったと正直に伝えてください。
- 記事に触れるときは、タイトルと URL（{SITE_URL}/blog/post.html#記事ID）を添えてください。
- 日本語で、わかりやすく簡潔に答えてください。"""

# ---------------------------------------------------------------------------
# Supabase を読む関数
# ---------------------------------------------------------------------------
_http = httpx.Client(
    base_url=f"{SUPABASE_URL}/rest/v1",
    headers={"apikey": SUPABASE_KEY},
    timeout=20,
)


def _get(table: str, params: dict) -> list[dict]:
    res = _http.get(f"/{table}", params=params)
    res.raise_for_status()
    return res.json()


def _as_list(value) -> list[str]:
    """text[] 列が配列でも "{a,b}" 形式の文字列でも、リストにそろえる。"""
    if isinstance(value, list):
        return [v for v in value if v]
    if isinstance(value, str):
        return [s.strip().strip('"') for s in value.strip("{}").split(",") if s.strip()]
    return []


def _post_line(p: dict) -> str:
    summary = f" ／ {p['summary']}" if p.get("summary") else ""
    return f"ID {p['id']}｜{p.get('date') or '日付なし'}｜{p.get('title')}{summary}"


def list_posts(limit: int = 20) -> str:
    rows = _get("posts", {
        "select": "id,title,date,summary",
        "order": "date.desc,id.desc",
        "limit": max(1, min(int(limit), 100)),
    })
    if not rows:
        return "記事はまだありません。"
    return "\n".join(_post_line(p) for p in rows)


def search_posts(keyword: str) -> str:
    # PostgREST の検索式を壊す記号は取り除く
    kw = re.sub(r'[,()*:"\\]', " ", keyword).strip()
    if not kw:
        return "検索語が空です。"
    pattern = "*" + re.sub(r"\s+", "*", kw) + "*"  # 空白は「間に何があってもよい」扱い
    rows = _get("posts", {
        "select": "id,title,date,summary",
        "or": f"(title.ilike.{pattern},summary.ilike.{pattern},content.ilike.{pattern})",
        "order": "date.desc,id.desc",
        "limit": 30,
    })
    if not rows:
        return f"「{keyword}」を含む記事は見つかりませんでした。"
    return "\n".join(_post_line(p) for p in rows)


def read_post(post_id: int) -> str:
    rows = _get("posts", {"select": "*", "id": f"eq.{int(post_id)}"})
    if not rows:
        return f"ID {post_id} の記事はありません。"
    p = rows[0]
    images = [f"{SUPABASE_URL}/storage/v1/object/public/{IMAGE_BUCKET}/{name}" for name in _as_list(p.get("images"))]
    videos = _as_list(p.get("videos"))
    lines = [
        f"タイトル: {p.get('title')}",
        f"日付: {p.get('date')}",
        f"URL: {SITE_URL}/blog/post.html#{p['id']}",
        f"概要: {p.get('summary') or '（なし）'}",
        "本文:",
        p.get("content") or "（本文なし）",
    ]
    if images:
        lines.append("画像: " + ", ".join(images))
    if videos:
        lines.append("動画: " + ", ".join(videos))
    return "\n".join(lines)


def list_projects() -> str:
    rows = _get("projects", {"select": "*", "order": "updated_at.desc"})
    if not rows:
        return "プロジェクトはまだありません。"
    label = {"ongoing": "進行中", "completed": "完了", "paused": "一時停止"}
    return "\n".join(
        f"{p.get('name')}｜{label.get(p.get('status'), p.get('status'))}｜進み具合 {p.get('progress')}%"
        f"｜最終更新 {p.get('updated_at')}｜{p.get('description') or ''}"
        for p in rows
    )


# ---------------------------------------------------------------------------
# Claude に渡す道具の説明
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "name": "list_posts",
        "description": "ブログ記事の一覧を新しい順に返す（ID・日付・タイトル・概要）。どんな記事があるか知りたいときや、最新の記事を探すときに使う。",
        "input_schema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "取得する件数（1〜100、省略時は20）"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_posts",
        "description": "タイトル・概要・本文にキーワードを含む記事を探す。テーマが決まっている質問のときに使う。見つからなければ言い換えた語でもう一度試す。",
        "input_schema": {
            "type": "object",
            "properties": {
                "keyword": {"type": "string", "description": "探す言葉（例: Supabase、VS Code）"},
            },
            "required": ["keyword"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_post",
        "description": "指定したIDの記事の本文・画像・動画を読む。要約や詳しい質問に答える前に必ず使う。IDは list_posts か search_posts で調べる。",
        "input_schema": {
            "type": "object",
            "properties": {
                "post_id": {"type": "integer", "description": "記事のID"},
            },
            "required": ["post_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_projects",
        "description": "プロジェクトの一覧（名前・状態・進み具合・最終更新日・説明）を返す。",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
]


def run_tool(name: str, args: dict) -> str:
    """Claude が選んだ道具を実行する。入力の形もここで確かめる。"""
    if name == "list_posts":
        limit = args.get("limit", 20)
        if not isinstance(limit, int):
            raise ValueError("limit は整数で指定してください")
        return list_posts(limit)
    if name == "search_posts":
        if not isinstance(args.get("keyword"), str):
            raise ValueError("keyword は文字列で指定してください")
        return search_posts(args["keyword"])
    if name == "read_post":
        if not isinstance(args.get("post_id"), int):
            raise ValueError("post_id は整数で指定してください")
        return read_post(args["post_id"])
    if name == "list_projects":
        return list_projects()
    raise ValueError(f"知らない道具です: {name}")


# ---------------------------------------------------------------------------
# エージェントのループ（③ 手書きのループ）
# ---------------------------------------------------------------------------
client = anthropic.Anthropic()


def ask(messages: list, question: str, verbose: bool = True) -> str:
    """質問を1つ処理する。messages には会話の履歴がたまっていく。"""
    messages.append({"role": "user", "content": question})

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages,
            # 安全上の理由で断られたとき、自動で別のモデルが続きを引き受ける
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        # Claude の返事は、道具の依頼も含めてそのまま履歴に足す
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason == "refusal":
            return "（この質問には回答できませんでした）"
        if response.stop_reason == "max_tokens" and any(b.type == "tool_use" for b in response.content):
            return "（回答が長くなりすぎて途中で止まりました。質問を短く分けてください）"

        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            return "".join(b.text for b in response.content if b.type == "text").strip()

        # 頼まれた道具を全部実行し、結果を1つのメッセージにまとめて返す
        results = []
        for call in tool_calls:
            if verbose:
                print(f"  🔧 {call.name} {call.input}", file=sys.stderr)
            try:
                output = run_tool(call.name, call.input)
                results.append({"type": "tool_result", "tool_use_id": call.id, "content": output})
            except (ValueError, httpx.HTTPError) as e:
                results.append({"type": "tool_result", "tool_use_id": call.id,
                                "content": f"エラー: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})

    return "（道具を使う回数の上限に達したため、途中で止めました）"


def main() -> None:
    messages: list = []
    try:
        if len(sys.argv) > 1:
            print(ask(messages, " ".join(sys.argv[1:])))
            return

        print("My Home のブログについて質問できます（終了: exit）")
        while True:
            try:
                question = input("\nあなた> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question.lower() in ("exit", "quit", "終了"):
                break
            if question:
                print("\nClaude> " + ask(messages, question))
    except anthropic.AuthenticationError:
        sys.exit("ログインしていないか、APIキーが正しくありません。`ant auth login` を実行するか、ANTHROPIC_API_KEY を設定してください。")
    except anthropic.RateLimitError:
        sys.exit("利用の上限に達しました。少し待ってからもう一度試してください。")
    except anthropic.APIConnectionError:
        sys.exit("Anthropic のサーバーに接続できませんでした。インターネット接続を確認してください。")
    except anthropic.APIStatusError as e:
        sys.exit(f"Claude API のエラーです（{e.status_code}）: {e.message}")


if __name__ == "__main__":
    main()
