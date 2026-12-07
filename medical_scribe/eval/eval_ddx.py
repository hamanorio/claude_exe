"""
鑑別診断モデルの比較評価スクリプト(Mac上のOllamaで実行。データは外部に送らない)

NEJM形式の症例データ(JSON: [{"病歴": ..., "最終診断": ..., "鑑別診断": ...}, ...])から
症例を選び、複数のOllamaモデルに同じ病歴を渡して、次の2つを自動で数えます。
  - 最終診断が正解と一致したか
  - 正解の診断名が、出力のどこか(鑑別診断の中など)に含まれていたか
診断名の表記ゆれ(バセドウ病/Graves病 など)は自動判定しきれないので、
全出力を CSV に保存し、医師が「要目視」の行を確認する前提です。

使い方:
  --data を省略すると、同じフォルダの NEJM_dataset8.json(構造化したNEJM症例15件)を使います。
    python3 eval_ddx.py --models gpt-oss:20b --num-predict 8192 --num-ctx 16384 --n 15 --out result.csv
  python3 eval_ddx.py --data NEJM_dataset6.json --train 学習に使ったデータ.json \
      --models swallow-8b-nejm swallow-8b --n 20 --out result.csv

  OpenAIのモデルと比べるときは、モデル名の頭に openai: を付けます(APIキーは環境変数 OPENAI_API_KEY)。
    export OPENAI_API_KEY=sk-...
    python3 eval_ddx.py --data 症例.json --models openai:gpt-5.6-sol swallow-8b-nejm --n 13 --out result.csv
  考える型のモデル(Qwen3, GPT-OSS)は、考える分も出力の上限に含まれるので上限を増やします。
    python3 eval_ddx.py --data 症例.json --models qwen3:14b --num-predict 8192 --num-ctx 16384 --out result.csv
    python3 eval_ddx.py --data 症例.json --models gpt-oss:20b --think low --num-predict 8192 --num-ctx 16384 --out result.csv
  チームでの検討(振り分け→専門医→反論→まとめ。研究用で、アプリでは使っていません)と比べるときは、頭に team: を付けます。
    python3 eval_ddx.py --data test_cases_20.json --models qwen3:8b team:qwen3:8b --n 20 --out team.csv
  病歴の前半だけを渡して難しくするときは --truncate 0.4 のように割合を指定します
  (決め手の検査結果などが伏せられ、強いモデルでも単独では迷う状況を作れます)。
  逐次診断(病歴の前半だけを見て、AIが質問や検査を自分で依頼しながら診断に迫る)は seq: を付けます。
    python3 eval_ddx.py --data 症例.json --models openai:gpt-5.6-luna seq:openai:gpt-5.6-luna \\
        --seq-start 0.3 --seq-turns 8 --out seq.csv
  OpenAIのモデルでもチームにできます(team:openai:モデル名)。専門医の数は --team-departments で変えられます。
    python3 eval_ddx.py --data 症例.json --models openai:gpt-5.6-luna team:openai:gpt-5.6-luna --out team56.csv
  ※ openai: のモデルには症例の文章が OpenAI(米国)に送られます。公開された症例や架空の症例だけに使い、
    実在の患者さんの情報は送らないでください。

  --train を指定すると、学習データと同じ病歴の症例を評価から除外します。
  学習に使っていない短い症例として test_cases_20.json(20症例)を同梱しています。
  途中で止めても、同じ --out で再実行すれば終わった症例は飛ばして続きから実行します。
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
OPENAI_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
SYSTEM_PROMPT = "あなたは医師を支援する医療AIです。病歴を読み、鑑別診断を挙げ、検証的推論を行い最終診断を考えてください。"
FIELDS = ["case_id", "model", "gold", "predicted_final", "final_match", "gold_in_output", "seconds", "output"]


def load_cases(path: str) -> list:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):  # {"data": [...]} のような形にも対応
        data = next((v for v in data.values() if isinstance(v, list)), [])
    cases = []
    for i, row in enumerate(data):
        if not isinstance(row, dict):
            continue
        if row.get("病歴") and row.get("最終診断"):
            cases.append({"case_id": i, "病歴": row["病歴"].strip(), "最終診断": row["最終診断"].strip()})
        elif isinstance(row.get("messages"), list):
            # 学習用の会話形式({"messages": [system, user, assistant]})にも対応する
            msgs = {m.get("role"): m.get("content", "") for m in row["messages"] if isinstance(m, dict)}
            history = re.sub(r"^\s*'?病歴'?\s*[:：]\s*", "", msgs.get("user", "")).strip()
            gold = re.search(r"'?最終診断'?\s*[:：]\s*(.+)", msgs.get("assistant", ""))
            if history and gold:
                cases.append({"case_id": i, "病歴": history, "最終診断": gold.group(1).strip()})
    return cases


def ask_openai(model: str, history: str, timeout: int = 900, system: str = SYSTEM_PROMPT, user: str = "") -> str:
    """OpenAIのAPIで同じ症例を解かせる(比較用)。推論型のモデルは temperature を指定できないので指定しない。"""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("環境変数 OPENAI_API_KEY が設定されていません")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user or f"'病歴': {history}"},
        ],
        # 推論型のモデルは、内部の思考にもこの上限を使うので大きめにする
        "max_completion_tokens": 16000,
    }
    req = urllib.request.Request(
        OPENAI_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            data = json.loads(res.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
    return (data["choices"][0]["message"].get("content") or "").strip()


# アプリ(app.py)と同じ条件で比べるため、考える型のモデルは初期設定で考える量を減らす
# (Qwen3は考えない、GPT-OSSは最小)。--think を指定した場合はそちらを使う
AUTO_THINK = {"qwen3": "false", "gpt-oss": "low"}


def think_for(model: str, think: str) -> str:
    if think != "auto":
        return think
    return next((v for prefix, v in AUTO_THINK.items() if model.lower().startswith(prefix)), "")


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # ddx_agents 等を読む


def make_llm(model: str, args, num_predict: int = 1024):
    """llm(prompt, system) -> str の形で、Ollama または OpenAI のモデルを呼ぶ関数を作る。"""

    def llm(prompt, system):
        if model.startswith("openai:"):
            return ask_openai(model[len("openai:") :], "", system=system, user=prompt)
        return ask_ollama(
            model,
            "",
            num_ctx=args.num_ctx,
            num_predict=num_predict,
            think=think_for(model, args.think),
            system=system,
            user=prompt,
        )

    return llm


def ask_team(model: str, history: str, args) -> str:
    """ddx_agents.run_team の4つの係の検討で解く(team:モデル名 のとき)。"""
    import ddx_agents

    result = ddx_agents.run_team(history, make_llm(model, args), departments_limit=args.team_departments)
    return ddx_agents.team_as_text(result)


def ask_sequential(model: str, history: str, args) -> str:
    """逐次診断(seq:モデル名 のとき): 病歴の前半だけを見た診断医AIが、情報係AIに質問や検査を
    依頼しながら診断に迫る。情報係は --gatekeeper のモデル(省略時は同じモデル)が務める。"""
    import sequential_dx

    initial = truncate_history(history, args.seq_start)
    result = sequential_dx.run_sequential(
        initial,
        history,
        make_llm(model, args, num_predict=512),
        make_llm(args.gatekeeper or model, args, num_predict=512),
        max_turns=args.seq_turns,
    )
    return sequential_dx.sequential_as_text(result)


def ask_model(model: str, history: str, args) -> str:
    if model.startswith("openai:"):
        return ask_openai(model[len("openai:") :], history)
    if model.startswith("team:"):
        return ask_team(model[len("team:") :], history, args)
    if model.startswith("seq:"):
        return ask_sequential(model[len("seq:") :], history, args)
    return ask_ollama(
        model, history, num_ctx=args.num_ctx, num_predict=args.num_predict, think=think_for(model, args.think)
    )


def strip_thinking(text: str) -> str:
    """考える型のモデル(Qwen3など)が出力に混ぜる <think>…</think> を取り除き、答えの部分だけにする。"""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in text:  # 考えている途中で出力の上限に達した
        text = text.split("<think>")[0]
    return text.strip()


def ask_ollama(
    model: str,
    history: str,
    timeout: int = 3600,
    num_ctx: int = 8192,
    num_predict: int = 1536,
    think: str = "",
    system: str = SYSTEM_PROMPT,
    user: str = "",
) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user or f"'病歴': {history}"},  # 学習データと同じ形式
        ],
        "stream": False,
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    if think:
        # 考える型のモデルだけに指定する(対応していないモデルに送るとエラーになる)。
        # Qwen3 は true/false、GPT-OSS は low/medium/high で考える量を指定する
        payload["think"] = {"true": True, "false": False}.get(think, think)
    req = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            message = json.loads(res.read().decode("utf-8"))["message"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
    # 新しいOllamaでは、考えた過程は message["thinking"] に分かれて返るので content だけを使う
    return strip_thinking(message.get("content", ""))


def truncate_history(history: str, fraction: float) -> str:
    """病歴の前から fraction の割合だけを残す(文の途中で切らないよう、直前の句点で切る)。
    NEJMの症例は、初診時の訴え → 診察 → 検査 → 経過 の順に書かれていることが多いので、
    前半だけを渡すと、決め手になる検査結果を伏せた「情報が少ない段階」の症例になる。
    """
    if fraction >= 1.0:
        return history
    cut = max(1, int(len(history) * fraction))
    end = max(history.rfind(p, 0, cut) for p in "。．.")
    return history[: end + 1] if end > cut * 0.5 else history[:cut]


def normalize(text: str) -> str:
    """比較用に、空白・記号・括弧内の補足・「〜の疑い」などを取り除く。"""
    text = re.sub(r"[（(][^）)]*[）)]", "", text)
    text = re.sub(r"[\s*#'\"「」『』：:。、,.・\-—]", "", text)
    text = re.sub(r"(の疑い|疑い|と考えられる|である)$", "", text)
    return text.lower()


def _clean(line: str) -> str:
    """行頭の見出し記号・番号(## 3. / **/ - / 【)と、行末の記号を取り除く。"""
    line = re.sub(r"^[\s#*'\"\-・>【\[]*(?:[0-9０-９]+[.．)）]\s*)?[\s*'\"【]*", "", line)
    return re.sub(r"[\s*'\"】\]：:。、]+$", "", line)


def _pick(text: str) -> str:
    """太字(**X**)があればその中身を、なければ文をそのまま返す。"""
    bold = re.search(r"\*\*([^*]+?)\*\*", text)
    picked = bold.group(1) if bold else text
    picked = re.sub(r"(が|は)?(最も)?(可能性の高い|考えられる)診断.*$", "", picked)
    return _clean(picked)


def extract_final(output: str) -> str:
    """出力から最終診断を取り出す。

    本文中の「…最終診断を考えます」のような言及ではなく、行頭が「最終診断」で始まる
    見出し(## 最終診断 / **最終診断:** / '最終診断': X / 3. 最終診断)のうち最後のものを使う。
    見出しの後ろが「以下の診断が考えられます」のような前置きなら、次の行を診断とみなす。
    """
    lines = output.splitlines()
    heads = [i for i, ln in enumerate(lines) if _clean(ln).startswith("最終診断")]
    if not heads:
        return ""
    i = heads[-1]
    rest = re.sub(r"^最終診断[^:：]*[:：]?[\s*'\"】]*", "", _clean(lines[i]), count=1).strip()
    candidates = [rest] if rest else []
    candidates += [ln for ln in lines[i + 1 :] if _clean(ln)]
    for cand in candidates[:4]:
        cand = cand.strip()
        if re.search(r"(以下|次の)[^。]*(考えられ|挙げ|示し|まとめ)|[:：]\s*$", cand) and "**" not in cand:
            continue  # 前置きの文は飛ばす
        return _pick(cand)
    return _pick(candidates[0]) if candidates else ""


def is_match(gold: str, predicted: str) -> bool:
    g, p = normalize(gold), normalize(predicted)
    if not g or not p:
        return False
    # 予測が正解を含む(「バセドウ病」⊂「バセドウ病による甲状腺中毒症」)なら一致。
    # 予測が正解の一部だけ(「肺炎」⊂「市中肺炎」)の場合は、短すぎると曖昧なので目視に回す
    return g in p or (p in g and len(p) >= 0.6 * len(g))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--data",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "NEJM_dataset8.json"),
        help="評価に使う症例JSON(省略時は同じフォルダの NEJM_dataset8.json: 構造化したNEJM症例15件)",
    )
    ap.add_argument("--train", nargs="*", default=[], help="学習に使ったJSON(同じ病歴の症例を除外する)")
    ap.add_argument("--models", nargs="+", required=True, help="比較するOllamaのモデル名")
    ap.add_argument("--n", type=int, default=20, help="評価する症例数")
    ap.add_argument("--seed", type=int, default=0, help="症例の選び方(同じ値なら同じ症例)")
    ap.add_argument("--max-chars", type=int, default=4000, help="これより長い病歴は除外(16GBのMacで遅くなりすぎないように。NEJM_dataset8 は最長3,300字程度)")
    ap.add_argument("--num-ctx", type=int, default=8192, help="長い症例(NEJMの症例記録など)を使うときは16384などに増やす")
    ap.add_argument(
        "--num-predict",
        type=int,
        default=1536,
        help="1回の出力の上限(トークン)。考える型のモデル(Qwen3, GPT-OSS)は考える分も含むので8192などに増やす",
    )
    ap.add_argument(
        "--think",
        default="auto",
        choices=["auto", "", "true", "false", "low", "medium", "high"],
        help="考える型のモデルの考える量。auto(初期値)はアプリと同じく Qwen3=false、GPT-OSS=low。"
        "Qwen3は true/false、GPT-OSSは low/medium/high で指定でき、\"\" はモデル任せ",
    )
    ap.add_argument(
        "--truncate",
        type=float,
        default=1.0,
        help="病歴の前から何割だけを渡すか(例: 0.4 で前半4割)。決め手の検査結果などを伏せて難しくする",
    )
    ap.add_argument("--seq-start", type=float, default=0.3, help="seq: のとき、最初に見せる病歴の割合")
    ap.add_argument("--seq-turns", type=int, default=8, help="seq: のとき、質問・検査を依頼できる最大回数")
    ap.add_argument("--gatekeeper", default="", help="seq: のとき、症例の全文を持って答える情報係のモデル(省略時は同じ)")
    ap.add_argument(
        "--team-departments", type=int, default=2, help="team: のとき、意見を聞く専門医(診療科)の最大数"
    )
    ap.add_argument("--out", default="eval_result.csv")
    args = ap.parse_args()

    if any("openai:" in m for m in args.models + [args.gatekeeper]):
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("openai: のモデルを使うには、先に export OPENAI_API_KEY=... を実行してください。")
        print("※ openai: のモデルには症例の文章がOpenAIに送られます(実在の患者情報は含めないでください)")
    cases = load_cases(args.data)
    train_histories = set()
    for path in args.train:
        train_histories |= {c["病歴"] for c in load_cases(path)}
    pool = [c for c in cases if c["病歴"] not in train_histories and len(c["病歴"]) <= args.max_chars]
    print(f"症例: 全{len(cases)}件 → 学習データ・長すぎる症例を除いて{len(pool)}件")
    if not pool:
        sys.exit("評価できる症例がありません。--data と --train の組み合わせを確認してください。")
    random.Random(args.seed).shuffle(pool)
    selected = pool[: args.n]

    check_ollama(args.models)

    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8-sig") as fh:
            # エラーで終わった症例は「済み」にせず、再実行したときにやり直す
            done = {(r["case_id"], r["model"]) for r in csv.DictReader(fh) if not r["output"].startswith("(エラー:")}
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        # モデルの入れ替えが少なくなるよう、モデルごとにまとめて実行する
        for model in args.models:
            for k, case in enumerate(selected, 1):
                if (str(case["case_id"]), model) in done:
                    continue
                print(f"[{model}] {k}/{len(selected)} 症例{case['case_id']} …", end="", flush=True)
                start = time.time()
                try:
                    # seq: は全文を情報係に渡し、最初に見せる割合は --seq-start で決める
                    history = case["病歴"] if model.startswith("seq:") else truncate_history(case["病歴"], args.truncate)
                    output = ask_model(model, history, args)
                except Exception as e:  # 1件の失敗で全体を止めない
                    output = f"(エラー: {e})"
                final = extract_final(output)
                row = {
                    "case_id": case["case_id"],
                    "model": model,
                    "gold": case["最終診断"],
                    "predicted_final": final,
                    "final_match": "○" if is_match(case["最終診断"], final) else "要目視",
                    # チームの出力は各係の検討の記録も含むので、記録より前(まとめの鑑別)だけで判定する
                    "gold_in_output": "○"
                    if normalize(case["最終診断"]) in normalize(output.split("## 検討の記録")[0])
                    else "要目視",
                    "seconds": round(time.time() - start, 1),
                    "output": output,
                }
                writer.writerow(row)
                fh.flush()
                if output.startswith("(エラー:"):
                    print(f" {output[:300]}")  # 原因が分かるよう、エラーの内容をそのまま出す
                else:
                    print(f" {row['seconds']}秒 最終診断:{row['final_match']}")

    summarize(args.out, args.models)


def check_ollama(models: list) -> None:
    """実行前に、Ollamaが起動しているか・指定したモデルが入っているかを確かめる。
    (起動していないと全症例が一瞬でエラーになり、原因が分かりにくいため)"""
    local = []
    for m in models:
        m = re.sub(r"^(team|seq):", "", m)
        if not m.startswith("openai:"):
            local.append(m)
    if not local:
        return
    try:
        with urllib.request.urlopen(OLLAMA_URL.replace("/api/chat", "/api/tags"), timeout=10) as res:
            names = [x["name"] for x in json.loads(res.read().decode("utf-8")).get("models", [])]
    except Exception as e:
        sys.exit(
            f"Ollamaに接続できません({e})。\n"
            "Ollamaのアプリを起動するか、別のターミナルで `ollama serve` を実行してから、もう一度実行してください。"
        )
    # 「qwen3:8b」と「qwen3:8b」、タグなしの「swallow-8b-nejm」と「swallow-8b-nejm:latest」を同じとみなす
    have = set(names) | {n.removesuffix(":latest") for n in names}
    missing = [m for m in dict.fromkeys(local) if m not in have and m.removesuffix(":latest") not in have]
    if missing:
        lines = [f"次のモデルがOllamaに入っていません: {'、'.join(missing)}", "入れるには:"]
        for m in missing:
            if "nejm" in m:
                lines.append(f"  {m}: 自作のモデルです。GGUFファイルとModelfileから `ollama create {m} -f Modelfile` で登録してください")
            else:
                lines.append(f"  ollama pull {m}")
        lines.append(f"今入っているモデル: {'、'.join(names) or '(なし)'}")
        sys.exit("\n".join(lines))


def latest_rows(rows: list) -> list:
    """同じ症例・同じモデルの行が複数あれば(エラー後のやり直しなど)、最後の行だけを残す。"""
    latest = {}
    for r in rows:
        latest[(r["case_id"], r["model"])] = r
    return list(latest.values())


def summarize(path: str, models: list) -> None:
    with open(path, encoding="utf-8-sig") as fh:
        rows = latest_rows(list(csv.DictReader(fh)))
    print("\n=== 集計(自動判定。表記ゆれは「要目視」に含まれるので、CSVで確認してください) ===")
    for model in models:
        rs = [r for r in rows if r["model"] == model]
        if not rs:
            continue
        final_ok = sum(r["final_match"] == "○" for r in rs)
        in_out = sum(r["gold_in_output"] == "○" for r in rs)
        avg = sum(float(r["seconds"]) for r in rs) / len(rs)
        print(f"{model}: 最終診断一致 {final_ok}/{len(rs)}  正解が出力内にあり {in_out}/{len(rs)}  平均{avg:.0f}秒/件")


if __name__ == "__main__":
    main()
