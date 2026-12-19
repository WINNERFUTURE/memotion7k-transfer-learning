# 数据与预训练模型

项目使用公开的 Memotion 整理版数据副本，按其 train / validation / test 划分读取。数据接口和划分说明见 [MTEB MMSoc Memotion](https://huggingface.co/datasets/mteb/MMSoc_Memotion_corrected)。原始任务见 [SemEval-2020 Task 8](https://aclanthology.org/2020.semeval-1.99/)。

原项目下载脚本 `src/download_official_images.py` 从 Hugging Face 数据服务接口获取图文记录和图片。数据完整后，整理为 `data/memotion_splits.csv` 与 `data/split_images/`。本仓库不重新分发完整图片集。

预训练模型：

- [google-bert/bert-base-uncased](https://huggingface.co/google-bert/bert-base-uncased)
- [laion/CLIP-ViT-B-32-laion2B-s34B-b79K](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K)

将模型下载到 Hugging Face 缓存目录，或按 `src/features.py` 中的路径放到 `models/hf_cache/`。请遵守数据集、图片和模型各自的许可条款。

标签映射为 `not_sarcastic` = 0，其余三个讽刺等级 = 1。数据处理使用校正文本优先，空文本回退到 OCR 文本。
