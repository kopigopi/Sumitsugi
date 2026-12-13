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

墨継ぎは、日本語の OCR テキストで `<mask>` に置き換えた箇所を前後の文脈から予測し、候補を確率の高い順に提示します。

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　**かさ**　3.61%　　**カサ**　3.54%

この文では、三つの候補はいずれも雨傘を指し、「かさ」と読みます。原本と照らし合わせて、漢字・ひらがな・カタカナのどの表記が使われているかを確認します。

## 使い方

OCR で読み取った文章から校正したい箇所を選び、予想されるトークン数だけ `<mask>` を入力します。1 トークンが複数の文字を含むこともあります。[実行例](../README.md#try-one-gap) では、最初のマスクに対する上位 3 件を表示します。

## 開発セットでの評価

OCR 出力と正解文を照合し、文字の置換が起きた箇所に対応するトークンを正解文中でマスクしました。開発セットで第一候補の正解率が最も高いチェックポイントを選びました。

84 ページの 3,083 トークンで、第一候補の正解率はベースモデルの 36.91% から **62.15%** に上がり、上位 5 件に正解を含む割合は **81.25%** に達しました。置換が連続した 231 区間のうち、ベースモデルは 38 区間、墨継ぎは **112 区間**を完全に復元しました。

[全指標](../results/dev-750.json)　·　[データの準備](data.md)　·　[学習条件](recipe.md)　·　[Apache 2.0](../LICENSE)　·　[原モデルの MIT ライセンス](../LICENSE.upstream)
