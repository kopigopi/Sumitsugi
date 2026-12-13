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

扫描件上一处字迹模糊，前后文能帮我们缩小候选范围。把可疑位置替换为 `<mask>`，墨継ぎ会根据双侧上下文给出候选及概率。

> 雨が降っているので、**▢** をさして歩いた。<br>
> **傘**　87.03%　　**かさ**　3.61%　　**カサ**　3.54%

前三个候选都读作 *kasa*。从“下雨了，撑着它走路”可以推断这里说的是伞。究竟用了汉字、平假名还是片假名，还得对照原图。

## 使用边界

[快速运行示例](../README.md#try-one-gap)接受文本输入。每个掩码对应一个 token，可能覆盖多个字符。图像识别、错误定位和缺失长度估计需要由上游完成。用于校对时，建议保留原文与扫描图，供人工对照。

## 开发集表现

将 OCR 草稿与正确文本对齐，在正确文本中遮住发生替换的位置。在 84 页、3,083 个掩码 token 上，首选命中率由 36.91% 提升至 **62.15%**，前五候选命中率达到 **81.25%**。231 个连续错误片段中，完整恢复数量从 38 增至 112。浊音及半浊音类则从 65 个中答对 45 个降至 42 个。

开发集用于选择模型。这里已知错误位置和目标 token 数，结果不能直接换算成整页 OCR 字符错误率降幅。本版未报告独立测试集成绩。

[全部指标](../results/dev-750.json)　·　[数据准备](data.zh-CN.md)　·　[训练方法](recipe.md)　·　[Apache 2.0](../LICENSE)　·　[上游 MIT 声明](../LICENSE.upstream)
