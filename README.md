# 深度学习实验室

SST‑2 sentiment classification · MNIST dimensionality reduction

两个问题贯穿这组实验。短句分类中，如何让推理时的词表与训练保持一致？压缩手写数字时，保留相同维数，PCA 和自编码器分别损失多少信息？

![MNIST 同一组输入的重建效果](results/reconstruction.png)

## 快速开始

建议使用 Python 3.10，在仓库根目录创建并激活独立虚拟环境。安装依赖后，以下检查无需原始数据或训练权重。

```
python -m pip install -r requirements.txt
python -m unittest -v
```

## MNIST 重建实验

```
python pca_mnist.py
python ae_mnist.py --latent_dim 2
python ae_mnist.py --latent_dim 32
python compare.py
```

首次运行由 torchvision 下载 MNIST。pca_mnist.py 用 2,000 张样本演示协方差矩阵特征分解、[二维投影](results/projection_2d_k2.png)及[64 维重建](results/projection_recon_k64.png)。compare.py 单独使用 60,000 张训练图拟合 PCA，并对相同的 10,000 张测试图比较重建误差。输入像素归一化到 0–1，评分时不裁剪 PCA 输出。

| 潜在维数 | PCA 均方误差 | 自编码器均方误差 |
|---|---:|---:|
| 2 | 0.055669 | 0.043497 |
| 32 | 0.016828 | 0.006434 |

两组自编码器使用已有训练权重复测。重训默认 10 轮，结果会随环境和初始化变化。[指标 CSV](results/metrics.csv) · [累计解释方差](results/variance.png)

## SST‑2 英文电影评论分类

```
python sentiment.py --model rnn
python predict.py "A wonderful movie."
python predict.py
```

首次加载通过 Hugging Face datasets 获取 [GLUE SST‑2](https://huggingface.co/datasets/nyu-mll/glue)。已有 Arrow 流缓存时，可提供 data/glue-train.arrow 和 data/glue-validation.arrow。训练集 67,349 条，验证集 872 条。词表仅由训练集生成，英文转小写并按字母数字分词，低频和未登录词映射到未知标记。

训练同时保存模型参数、vocab.json 和 config.json 到 exp2_outputs/。不带文本运行 predict.py 会评估完整验证集。可切换 --model gru 或 --model lstm，配合 --out_dir runs/gru 和对应的 predict.py --directory runs/gru 分开存储实验。

在旧版 RNN 权重上按原训练集顺序和默认参数重建词表，验证准确率 **79.93%**（697/872）。新代码另跑一轮训练，保存后重新加载得到 **76.15%**（664/872），与该轮训练时的验证结果一致。[历史准确率曲线](results/acc_curve.png) · [损失曲线](results/loss_curve.png)

仅在旧权重缺少配置且确认使用原默认参数、相同训练语料和排序时使用 python predict.py --legacy。该选项会重建并覆盖词表与配置。仓库不分发数据集或权重。
