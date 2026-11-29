# 日本語版 Floyd 問題の査読票 / Bilingual review worksheet

対象は PR #121 の日本語案 `unweighted_graph_distance-floyd-ja` です。
日本語としての読みやすさと、英語版と同じ実装を要求するかを判定してください。
入力と出力の対応を自分の言葉で記録してから、下の照合欄を開いてください。

## 日本語案を読んで回答する

```text
Floyd: V=[0,n); n=1..20 m=0..190 無向(u v)*m a b -> 最短辺数(不通=-1)
```

1. 入力を読む順序を説明してください。`(u v)*m` と最後の `a b` はそれぞれ何ですか。頂点番号の最小値・最大値は何ですか。
2. `最短辺数` は何を数えますか。`Floyd` から指定されているアルゴリズムを特定できますか。
3. 下の3入力について標準出力を記入してください。解釈に迷った表現があれば、その箇所と別の読み方も記録してください。

| 入力（行内の空白は整数の区切り） | 予想する出力 |
|---|---|
| `3 2 0 1 1 2 2 0` | |
| `3 1 0 1 2 0` | |
| `1 0 0 0` | |

<details>
<summary>回答後に開く英語版と照合基準 / English counterpart and answer key</summary>

```text
n=1..20 m=0..190 (u v)*m a b;undirected,V=[0,n);Floyd-Warshall: print min hops(a,b),unreachable=-1
```

Read `n m`, then `m` undirected edge pairs, then the query vertices `a b`.
Vertex IDs range from 0 through n−1. Use Floyd–Warshall to compute the minimum
number of edges from a to b. Print one integer on its own line.

| 入力例 | 標準出力 | 理由 |
|---|---:|---|
| 1 | 2 | 無向辺を逆向きにたどって 2 → 1 → 0 と進む |
| 2 | −1 | 頂点2は孤立しており、0へ到達できない |
| 3 | 0 | 始点と終点が同じなので辺を通る必要がない |

If the English wording supplied information you could not infer from the
Japanese wording, identify the missing information in your rationale.

</details>

## 判定を記録する / Record the decision

`floyd-ja-proposed-review-packet` の `review-submission-template.json` を私的な作業用コピーにします。
`semantics` 配列から対象の `row_id` を選び、次の識別値を確認してください。

| 項目 | SHA-256 |
|---|---|
| Candidate row | `ec96fef34bb002ff94e4ac5dc32a408ac38acdb95c98db6755317294ebf255da` |
| Proposed membership | `5ebea3a46ffc1dfd4ea7c19315e090e9bd30b16717898831f60ccc29ab80ebdc` |

- 意味と読みやすさを確認できた場合は `APPROVE`、修正が必要な場合は `REJECT` を選びます。未判定なら `PENDING` のままにします。
- 判定する場合は `reviewer` に査読者ID、`review_date` に日付（YYYY-MM-DD）、`rationale` に判断の根拠を1行で記入します。記述式の回答を証拠ファイルに保存し、`evidence` にそのファイル名とSHA-256を記入します。ほかの課題と権利欄は各担当者が判定します。
- 記入後のファイルと証拠は非公開で保管してください。下のコマンドで候補の識別値と証拠ファイルを照合できます。この構造検査の後も、査読者の権限確認と採用判断は別途必要です。

From the proposal branch, use the original GitHub Actions archive 15288796645
as `refinement.zip`. To regenerate the blank packet and validate a private copy:

```sh
PYTHONPATH=src python -m scripts.audit_curriculum_provenance --refinement-zip refinement.zip --floyd-proposal --output-dir floyd-packet
PYTHONPATH=src python -m scripts.audit_curriculum_provenance --refinement-zip refinement.zip --floyd-proposal --submission private/submission.json --evidence-dir private/evidence
```
