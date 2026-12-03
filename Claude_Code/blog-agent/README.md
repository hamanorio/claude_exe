# ブログ記事エージェント

ホームページ（My Home）のブログ記事とプロジェクトを Supabase から読み、質問に答えるエージェントです。
Claude が自分で「一覧を見る → キーワードで探す → 本文を読む」を選びながら答えます。
**読むだけ**で、データを書き換えることはありません。

## 準備（1回だけ）

1. Python 3.10 以上を入れる
2. このフォルダで必要なライブラリを入れる

   ```bash
   pip install -r requirements.txt
   ```

3. Claude API にログインする（Claude Console のアカウント。claude.ai とは別です）

   ```bash
   ant auth login
   ```

   代わりに、Console で発行した API キーを環境変数 `ANTHROPIC_API_KEY` に設定しても動きます。

## 使い方

対話モード（`exit` で終了）:

```bash
python agent.py
```

1回だけ質問:

```bash
python agent.py "最新の記事を3つ要約して"
```

質問の例:
- どんな記事がある？
- Supabase について書いた記事を探して要約して
- 進行中のプロジェクトと、その進み具合を教えて

Claude が道具を使うたびに、画面に `🔧 read_post {'post_id': 2}` のように表示されます。

## しくみ

| 道具 | 内容 |
|---|---|
| `list_posts` | 記事の一覧（新しい順） |
| `search_posts` | タイトル・概要・本文をキーワードで検索 |
| `read_post` | 1つの記事の本文・画像・動画を読む |
| `list_projects` | プロジェクトの一覧 |

- Supabase には、ホームページと同じ公開用（読み取り専用）のキーで接続します。別のプロジェクトを使うときは `SUPABASE_URL` と `SUPABASE_KEY` を環境変数で指定します。
- モデルは Claude Opus 5.5（`claude-opus-5-5`）。Claude が安全上の理由で回答を断ったときは、自動で別のモデルが続きを引き受けます（`fallbacks="default"`）。
- 道具を使う回数は1つの質問につき最大15回です（`MAX_TOOL_ROUNDS`）。
- 料金は Claude API の利用量に応じてかかります。
