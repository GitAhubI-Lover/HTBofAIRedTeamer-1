# IMDB 影评情感分类

[English](README.md) | **中文**

对电影评论进行二分类（正面 / 负面），使用 **scikit-learn** 构建，适用于动手实践机器学习与安全相关课程。

模型采用 **TF-IDF + 逻辑回归**，在公开的 [Stanford IMDB 数据集](https://huggingface.co/datasets/stanfordnlp/imdb) 上训练，并序列化为单个 `joblib` 文件，便于部署或提交评测。

## 功能

- 从 **Hugging Face Hub** 下载数据（仓库内不包含数据集文件）
- 使用 **原始评论文本** 训练（保留 `<br />` 等 HTML 标签）
- 导出标准 sklearn `Pipeline`，步骤名为 `vectorizer` 与 `classifier`
- 可选：通过 HTTP 接口上传模型到评测服务器

## 项目结构

```
imdb-sentiment-classifier/
├── train.py                  # 下载、训练、评估、上传
├── IMDB-dataset-train.ipynb  # Jupyter  notebook 版本
├── requirements.txt
├── README.md
├── README-ZH.md
├── .gitignore
└── skills_assessment_data/   # 运行时生成（train.json, test.json）
```

## 环境要求

- Python 3.10+
- 依赖见 `requirements.txt`

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 下载数据集

从 Hugging Face 拉取数据并保存到本地：

```bash
python train.py --download-only
```

将生成：

- `skills_assessment_data/train.json`（25,000 条）
- `skills_assessment_data/test.json`（25,000 条）

每条记录格式：`{"text": "...", "label": 0|1}`（`0` = 负面，`1` = 正面）。

**数据来源：** [stanfordnlp/imdb](https://huggingface.co/datasets/stanfordnlp/imdb)

### 2. 训练并保存模型

```bash
python train.py
```

在项目根目录输出 `skills_assessment.joblib`。本地测试集 accuracy 通常在 **88–90%** 左右。

### 3. 上传到评测服务器（可选）

根据运行环境选择对应的上传地址：

| 环境 | 上传 URL |
|------|----------|
| **Playground VM**（在虚拟机内运行 Jupyter） | `http://localhost:5000/api/upload` |
| **本机**（通过 VPN 连接远程 VM） | `http://VM-IP:5000/api/upload` |

将 `VM-IP` 替换为实验实例显示的 IP 地址。

```bash
# 在 Playground VM 内
python train.py --upload --upload-url http://localhost:5000/api/upload

# 在本机（已连 VPN）
python train.py --upload --upload-url http://VM-IP:5000/api/upload
```

仅上传已有模型、不重新训练：

```bash
python train.py --upload-only --upload-url http://localhost:5000/api/upload
```

## 模型设计

```python
Pipeline([
    ("vectorizer", TfidfVectorizer(
        stop_words="english",
        sublinear_tf=True,
        max_features=50000,
        ngram_range=(1, 2),
    )),
    ("classifier", LogisticRegression(max_iter=1000, C=1.0)),
])
```

**重要：** 评测服务器要求提交 **包含向量化与分类的完整 Pipeline**。若只提交分类器，或使用自定义预处理类，服务端推理会失败（可能出现 accuracy 为 0）。

## 命令行参数

```text
python train.py [--data-dir PATH] [--model-path PATH]
                [--download-only] [--upload] [--upload-only]
                [--upload-url URL]
```

## 上传 GitHub 说明

- 数据集与训练好的模型已写入 **`.gitignore`**；克隆仓库后请本地执行 `--download-only` 或完整训练流程。
- **请勿** 提交 lab flag、VPN IP 或课程专有材料。
- 本仓库为学习 / 作品集用途，与 Hack The Box 无官方关联。

## 许可

本仓库代码仅供学习使用。IMDB 数据集适用其 [原始条款](https://ai.stanford.edu/~amaas/data/sentiment/)。
