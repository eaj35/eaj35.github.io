# 字迹识别 · 上传图片，返回文字

一个**完全跑在浏览器里**的手写字符识别器：用户上传图片 → 前端完成灰度化、二值化、字符分割与归一化 → 内嵌的 MLP 前向传播 → 返回识别文字与逐字符置信度。

**在线体验**：https://eaj35.github.io/handwriting/

零后端、零 CDN、零 API Key、图片不离开本机。整个功能是单个 `index.html`（约 1.16 MB），双击本地文件也能用。

## 能识别什么

36 类：`0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ`。适合单行、字符分离、白底黑字（也支持黑底白字）的手写图片。

| 指标 | 数值 |
|---|---|
| 验证集准确率 | **92.15%** |
| 数字 0–9 | 97.24% |
| 字母 A–Z | 90.19% |
| 网络 | `784 → 256 → 36`，ReLU + Softmax，交叉熵 + Adam |
| 训练 / 验证样本 | 144,000 / 28,800（按类别平衡采样） |
| 前端识别耗时 | 约 17 ms（996×108 示例图，9 个字符） |

最易混淆：`L↔I`、`G↔Q`、`O↔0`、`5↔S`。这些是单字符层面的固有歧义，没有 CTC / 语言模型纠错。

## 数据与 GitHub 资源

数据全部来自公开资源，通过 `download_data.py` 获取：

| 来源 | 用途 |
|---|---|
| [akshaybahadur21/Alphabet-Recognition-EMNIST](https://github.com/akshaybahadur21/Alphabet-Recognition-EMNIST) | EMNIST Letters 原始 idx-gzip，A–Z，124,800 训练 / 20,800 测试 |
| [Keras MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) | MNIST 0–9，60,000 训练 / 10,000 测试 |

调研过但未采用：[opencv_zoo CRNN 中文 ONNX](https://github.com/opencv/opencv_zoo/tree/main/models/text_recognition_crnn)（LFS 模型 + wasm 运行时，静态页离线化代价高，且需文本检测与 CTC 解码）、[HanziLookupJS](https://github.com/gugray/HanziLookupJS)（输入需笔迹坐标而非图片）、[shubhammor0403/EMNIST](https://github.com/shubhammor0403/EMNIST) 的 Keras 权重。详细取舍写在页面第 04 节。

**关键坑**：EMNIST 原图是横置的，必须 `transpose(0,2,1)` 才是正向字母，否则模型学的是旋转 90° 的字符。

## 文件清单

| 文件 | 说明 |
|---|---|
| `index.html` | **成品**：单文件页面，含识别器 + 完整实现过程文档 |
| `download_data.py` | 通过 GitHub Git Blob API + Keras 源下载数据 |
| `train_hwr.py` | 纯 NumPy 手写前向/反向传播、Adam、平衡采样、平移增强、导出权重 |
| `build_html.py` | 把权重、训练曲线、真实手写示例图、文档打包成单文件 HTML |
| `model.json` | 训练产物：base64 float32 权重、指标、训练曲线、分类别准确率 |
| `verify_pipeline.js` | 开发期验证脚本：在 Node 里执行页面真实 JS，验证上传→识别链路 |

`data/` 目录（约 57 MB 原始数据集）不入库，用 `download_data.py` 重新拉取。

## 复现

```bash
pip install numpy
GITHUB_TOKEN=ghp_xxx python download_data.py   # 拿数据
python train_hwr.py                             # 训练，约 45 秒，产出 model.json
python build_html.py                            # 产出 index.html
```

权重以 `base64(np.asarray(w, '<f4').tobytes())` 内嵌，JS 用 `atob` + `Float32Array` 还原，无需任何解析库。Python 与 JS 两侧推理已做过逐样本比对，概率误差在 1e-7 量级。

## 局限

教学/演示级，不是通用 OCR：不识别汉字与标点；连笔字会粘成一个字符；`i`/`j` 的点可能被切碎；真实手机拍摄的倾斜、阴影、背景纹理会明显降低准确率。不可用于身份鉴别、笔迹鉴定、阅卷或票据识别。

完整说明见页面第 06 节。
