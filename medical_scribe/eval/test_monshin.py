"""
問診アシスタント(monshin.py)の、LLMの出力の読み取りと記録のテスト。

  python3 test_monshin.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import monshin  # noqa: E402


def check(name, got, expected, failures):
    if got != expected:
        failures.append(f"{name}: 期待 {expected} / 実際 {got}")


def main() -> None:
    failures = []
    # 太字・番号・箇条書きの記号・全角括弧・半角の区切りが混ざっても読める
    out = (
        "前置きの文です。\n**鑑別:** 溶連菌性咽頭炎(高)、伝染性単核球症（中）、ウイルス性咽頭炎\n"
        "見逃し注意: 扁桃周囲膿瘍、急性喉頭蓋炎\n1. 質問: 咳はありますか｜ウイルス性との区別\n"
        "- 質問: つばが飲み込めますか | 喉頭蓋炎の除外\n診察: 前頸部リンパ節｜溶連菌"
    )
    r = monshin.parse_next_step(out)
    check("鑑別", [(d["name"], d["level"]) for d in r["ddx"]],
          [("溶連菌性咽頭炎", "高"), ("伝染性単核球症", "中"), ("ウイルス性咽頭炎", "")], failures)
    check("見逃し注意", r["must_not_miss"], ["扁桃周囲膿瘍", "急性喉頭蓋炎"], failures)
    check("質問", [(q["kind"], q["text"], q["purpose"]) for q in r["questions"]],
          [("質問", "咳はありますか", "ウイルス性との区別"), ("質問", "つばが飲み込めますか", "喉頭蓋炎の除外"),
           ("診察", "前頸部リンパ節", "溶連菌")], failures)
    check("見逃し注意なし", monshin.parse_next_step("見逃し注意: なし")["must_not_miss"], [], failures)

    # 答えが空の質問は記録しない。危険な兆候は答えから拾い、質問文からは拾わない
    case = monshin.new_case("70歳男性", "めまい")
    monshin.add_exchange(case, "呂律が回らないことはありますか", "")
    check("空欄は記録しない", len(case["exchanges"]), 0, failures)
    monshin.add_exchange(case, "呂律が回らないことはありますか", "いいえ、ありません")
    check("否定の答えは拾わない", monshin.red_flags(case), [], failures)
    monshin.add_exchange(case, "手足の動きはどうですか", "右手に力が入らない")
    check("症状の答えは拾う", any("脳卒中" in f for f in monshin.red_flags(case)), True, failures)
    check("医師のメモは「すでに聞いた質問」に入れない",
          "(医師のメモ)" in monshin.next_step_prompt({**case, "exchanges": case["exchanges"] + [
              {"question": "(医師のメモ)", "answer": "x", "source": "医師"}]}).split("【すでに聞いた質問】")[1], False, failures)

    # 鑑別を挙げずに断ったときは1回だけ答え直させ、それでも質問が無ければ定型の質問を出す
    good = "鑑別: 片頭痛(高)、緊張型頭痛(中)\n見逃し注意: くも膜下出血\n質問: 急に始まりましたか｜くも膜下出血の除外"
    refuse = "情報が不足しているため、鑑別診断を挙げることはできません。詳しい情報を教えてください。"
    case2 = monshin.new_case("40歳女性", "頭痛")

    def fake(outputs):
        calls = []

        def llm(prompt, system):
            calls.append(prompt)
            return outputs[len(calls) - 1]

        return llm, calls

    llm, calls = fake([good])
    r = monshin.suggest_next(case2, llm)
    check("1回目で読めれば答え直さない", (len(calls), r["retried"], r["fallback"]), (1, False, False), failures)
    llm, calls = fake([refuse, good])
    r = monshin.suggest_next(case2, llm)
    check("断ったら答え直す", (len(calls), r["retried"], [d["name"] for d in r["ddx"]]), (2, True, ["片頭痛", "緊張型頭痛"]), failures)
    check("答え直しの指示に前回の答えを含める", refuse in calls[1], True, failures)
    llm, calls = fake([refuse, refuse])
    r = monshin.suggest_next(case2, llm, n_questions=3)
    check("2回とも断ったら定型の質問", (r["fallback"], len(r["questions"]), r["ddx"]), (True, 3, []), failures)

    # 主訴ごとの確認リスト: 主訴で選ばれ、聞いた項目に印が付き、まだの項目が指示文に入る
    c3 = monshin.new_case("9歳男児", "両足に発疹が出ている")
    check("発疹のリストが選ばれる", [x["complaint"] for x in monshin.checklists(c3)], ["発疹"], failures)
    monshin.add_exchange(c3, "押すと色は消えますか", "消えません")
    items = {i["label"]: i["asked"] for i in monshin.checklists(c3)[0]["items"]}
    check("聞いた項目に印", items["押して色が消えるか(紫斑かどうか)"], True, failures)
    check("聞いていない項目は未確認", items["腹痛・関節痛"], False, failures)
    check("未確認の項目を指示文に入れる", "腹痛・関節痛" in monshin.next_step_prompt(c3), True, failures)
    check("当てはまる主訴がなければリストなし", monshin.checklists(monshin.new_case("", "眠れない")), [], failures)

    # 型の穴埋めや壊れた出力は読み取らない(弾いた結果空になれば、答え直しの仕組みが働く)
    broken = "鑑別: [list]、線維筋痛症? No.、線維筋痛症? No.\n見逃し注意: [list]\n質問: [question]\n質問: 患者さんへの質問文｜この質問で見分けたいこと"
    r = monshin.parse_next_step(broken)
    check("壊れた出力は読み取らない", (r["ddx"], r["must_not_miss"], r["questions"]), ([], [], []), failures)
    r = monshin.parse_next_step("鑑別: 片頭痛(高)、片頭痛(中)\n質問: 急に始まりましたか？｜除外\n質問: 急に始まりましたか？｜除外")
    check("重複はまとめ、質問文の？は残す", ([d["name"] for d in r["ddx"]], [q["text"] for q in r["questions"]]),
          (["片頭痛"], ["急に始まりましたか？"]), failures)
    llm, calls = fake([broken, good])
    r = monshin.suggest_next(case2, llm)
    check("壊れた出力なら答え直す", (len(calls), [d["name"] for d in r["ddx"]]), (2, ["片頭痛", "緊張型頭痛"]), failures)

    # 痛みの訴えには、部位別のリストに加えて共通の痛みのリスト(性質・皮膚など)を出す
    c4 = monshin.new_case("72歳女性", "右の脇腹が痛い")
    check("痛みの共通リストも出す", [x["complaint"] for x in monshin.checklists(c4)], ["腹痛", "痛み(共通)"], failures)
    check("痛む場所の皮膚を未確認として指示文に入れる", "痛む場所の皮膚" in monshin.next_step_prompt(c4), True, failures)

    # まだ聞いていない基本の確認は、LLMの提案とは別にプログラムで足す(リストごとに1つ、合わせて2つまで)
    monshin.add_exchange(c4, "どんな痛みですか", "ピリピリします")
    added = monshin.basic_check_questions(c4, [{"text": "おなかのどこが痛みますか"}])
    check("LLMが聞こうとしている項目は足さず、次の未確認を足す", [q["text"] for q in added],
          ["痛む場所は、始まったときから変わりましたか", "痛む場所の皮膚に、発疹や水ぶくれ、赤みはありますか"], failures)
    good_c4 = "鑑別: 尿管結石(高)\n見逃し注意: なし\n質問: 尿の色は赤くないですか｜尿管結石"
    llm, calls = fake([good_c4])
    r = monshin.suggest_next(c4, llm)
    check("提案の質問に基本の確認を足す", [q.get("basic", False) for q in r["questions"]], [False, True, True], failures)

    for f in failures:
        print("NG", f)
    print(f"{25 - len(failures)}/25 件OK")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
