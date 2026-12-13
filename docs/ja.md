![墨継ぎ](assets/cover.png)

<p align="center">
  <a href="https://github.com/kopigopi/Sumitsugi"><img alt="GitHub · Sumitsugi" height="26" src="https://img.shields.io/badge/GitHub-Sumitsugi-5368d9?logo=github&amp;logoColor=white&amp;labelColor=41444b"></a>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M"><img alt="Hugging Face · Sumitsugi-394M" height="26" src="https://img.shields.io/badge/Hugging%20Face-Sumitsugi--394M-ffcc45?logo=huggingface&amp;labelColor=41444b"></a>
  <br>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/blob/main/model.safetensors"><img alt="Safetensors · FP32" height="24" src="https://img.shields.io/badge/Safetensors-FP32-167f76?logo=pytorch&amp;logoColor=ff7959&amp;labelColor=41444b"></a>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/LICENSE"><img alt="License · Apache 2.0" height="24" src="https://img.shields.io/badge/License-Apache%202.0-dadfe7?logo=apache&amp;logoColor=white&amp;labelColor=41444b"></a>
</p>

[English](../README.md)　·　[简体中文](zh-CN.md)　·　[モデルを取得](https://huggingface.co/kopigopi/Sumitsugi-394M/tree/main)

# 墨継ぎ｜日本語 OCR の校正支援

原本の文字がかすれていて、読み方は分かっても表記が決められない。墨継ぎは、そうした箇所を前後の文脈から補い、候補を確率順に提示します。

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　**かさ**　3.61%　　**カサ**　3.54%

どれも「かさ」と読めます。原本の表記を残すには、候補を紙面と照らし合わせてください。入力はテキストで、画像の読み取りや誤りの検出は別途必要です。

## 使い方

[実行例](../README.md#try-one-gap) の入力文で、補いたい部分を `<mask>` に置き換えます。マスク一つが表すのは一トークンです。漢字一字と一トークンが常に対応するわけではありません。

## 開発セットでの評価

正解文と OCR 出力を照合し、置換が起きた箇所を正解文の中で隠しました。84 ページ、3,083 トークンを対象に、第一候補の正解率は 36.91% から **62.15%** に上がりました。連続した誤りでは 231 区間のうち 112 区間を完全に復元しました。一方、濁点・半濁点を含む分類では正解が 65 件中 45 件から 42 件に減りました。

誤りの位置と必要なトークン数は既知です。OCR 全体の文字誤り率や未知のテストセットでの性能は未評価です。

[全指標](../results/dev-750.json)　·　[学習条件](recipe.md)　·　[Apache 2.0](../LICENSE)　·　[原モデルの MIT ライセンス](../LICENSE.upstream)
