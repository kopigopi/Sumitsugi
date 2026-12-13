![墨継ぎ](assets/cover.png)

<p align="center">
  <a href="https://github.com/kopigopi/Sumitsugi"><img alt="GitHub · Sumitsugi" height="26" src="https://img.shields.io/badge/GitHub-Sumitsugi-5368d9?logo=github&amp;logoColor=white&amp;labelColor=41444b"></a>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M"><img alt="Hugging Face · Sumitsugi-394M" height="26" src="https://img.shields.io/badge/Hugging%20Face-Sumitsugi--394M-ffcc45?logo=huggingface&amp;labelColor=41444b"></a>
  <br>
  <a href="https://huggingface.co/kopigopi/Sumitsugi-394M/blob/main/model.safetensors"><img alt="Safetensors · FP32" height="24" src="https://img.shields.io/badge/Safetensors-FP32-167f76?logo=pytorch&amp;logoColor=ff7959&amp;labelColor=41444b"></a>
  <a href="https://github.com/kopigopi/Sumitsugi/blob/main/LICENSE"><img alt="License · Apache 2.0" height="24" src="https://img.shields.io/badge/License-Apache%202.0-dadfe7?logo=apache&amp;logoColor=white&amp;labelColor=41444b"></a>
</p>

[English](../README.md)　·　[日本語](ja.md)　·　[下载模型](https://huggingface.co/kopigopi/Sumitsugi-394M/tree/main)

# 墨継ぎ · 日语 OCR 文本补全

把日语 OCR 文本中的可疑部分替换为 `<mask>`，墨継ぎ会根据前后文预测原文，按概率列出候选。

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　**かさ**　3.61%　　**カサ**　3.54%

这三个候选都读作 *kasa*，在句中都指“伞”。校对时可以对照扫描件，判断原文用的是汉字、平假名还是片假名。

## 使用方法

先用 OCR 识别页面，标出待校对的位置，再按预计的 token 数填入 `<mask>`。每个掩码对应一个 token，可以包含多个字符。[运行示例](../README.md#try-one-gap)会列出第一个掩码处概率最高的三个候选。

## 开发集表现

我们将 OCR 草稿与参考文本对齐，在参考文本中遮住发生替换的 token，再按开发集首选命中率选择模型。

在 84 页的 3,083 个掩码 token 上，墨継ぎ的首选命中率从基座模型的 36.91% 提升至 **62.15%**，前五候选命中率达到 **81.25%**。在 231 个连续替换片段中，基座模型完整恢复了 38 个，墨継ぎ完整恢复了 **112 个**。

[全部指标](../results/dev-750.json)　·　[数据准备](data.md)　·　[训练方法](recipe.md)　·　[Apache 2.0](../LICENSE)　·　[上游 MIT 声明](../LICENSE.upstream)
