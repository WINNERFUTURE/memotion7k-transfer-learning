# Memotion 7K 小样本讽刺检测

课程项目，比较 BERT 与 CLIP 预训练表示和随机初始化模型在英文 meme 讽刺二分类中的表现，并检查不同训练样本量及简单图文融合。

## 当前材料

- `report/` 包含平实版中文汇报 PPT、PDF 和逐页讲稿。
- `results/` 包含小样本学习曲线数据、迁移对照结果和多模态消融结果。
- `src/` 包含数据获取、特征提取、分类、部分微调和本地演示代码。
- `docs/protocol.md` 记录当前数据处理和实验设置。

## 主要观察

在 549 条训练样本的部分微调实验中，双预训练组的 Macro-F1 三次都高于双随机组，平均值分别为 0.492 和 0.444。双预训练组 AUC 为 0.468，双随机组为 0.467，因此排序能力没有明显变化。冻结特征实验中差异不稳定。当前结果是探索性证据，不能据此断言迁移学习已在独立数据上得到确认。

图文交互检查中，循环错配图片只进行了一次，结果仅作探索。旧测试集曾在项目早期被查看，当前分析使用训练和验证划分，不能将验证划分称为全新测试集。

## 复现

先准备 Memotion 整理版数据、BERT 和 CLIP 权重。来源与获取步骤见 [`docs/data.md`](docs/data.md)。建议使用 Python 3.11，并在 CUDA 可用的 PyTorch 环境中运行。

安装通用依赖：

```powershell
python -m pip install -r requirements.txt
```

数据文件放在项目根目录的 `data/`，模型权重放在 `models/hf_cache/`。之后按顺序运行：

```powershell
python src/audit.py
python src/features.py
python src/study.py
python src/adapt.py
python src/extra.py
```

训练特征提取和微调需要本地图片及模型权重。`src/demo.py` 是本机演示服务，依赖 Windows OCR。项目不包含数据图片、预训练权重或生成的特征矩阵。

## 引用

请引用 Memotion 原任务论文和你使用的数据镜像。模型许可和数据许可请以各自上游页面为准。
