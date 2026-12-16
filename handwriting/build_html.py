#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把训练好的权重、真实手写示例图、实现过程打包成单文件静态 HTML。

产物 handwriting/index.html：
  - 零外部依赖、可离线双击打开
  - 上传图片 -> 浏览器内完成灰度/二值化/字符分割/归一化 -> MLP 前向传播 -> 返回文字
  - 内含完整实现过程、GitHub 资源调研、训练曲线与局限说明
"""
import base64
import gzip
import json
import os
import struct
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SAMPLE_TEXT = "HELLO2026"
SCALE = 3
GAP = 9


def png_bytes(gray):
    """用标准库把 2D uint8 灰度数组编码成 PNG（color type 0）。"""
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    h, w = gray.shape
    raw = b"".join(b"\x00" + gray[r].tobytes() for r in range(h))

    def chunk(tag, body):
        c = struct.pack(">I", len(body)) + tag + body
        return c + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def load_idx_images(path, transpose=False):
    raw = gzip.open(path, "rb").read()
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    assert magic == 2051
    a = np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, rows, cols).copy()
    if transpose:
        a = a.transpose(0, 2, 1)
    return a


def load_idx_labels(path):
    raw = gzip.open(path, "rb").read()
    return np.frombuffer(raw, dtype=np.uint8, offset=8).copy()


def model_weights():
    """读回训练好的权重，用来为示例图挑选模型认得的清晰样本。"""
    with open(os.path.join(HERE, "model.json"), encoding="utf-8") as f:
        m = json.load(f)
    f32 = lambda k: np.frombuffer(base64.b64decode(m[k]), dtype="<f4")
    W1 = f32("W1").reshape(784, 256)
    b1, b2 = f32("b1"), f32("b2")
    W2 = f32("W2").reshape(256, 36)
    labels = m["meta"]["labels"]

    def prob(X):
        h = np.maximum(0, X @ W1 + b1)
        o = h @ W2 + b2
        e = np.exp(o - o.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    return prob, labels


def frontend_like(pick):
    """模拟浏览器端的处理链路，把一张 28x28 训练图变成送进网络的 784 维向量。

    放大 3 倍 -> 二值化 -> 裁边 -> 等比缩到 20 -> 质心居中放进 28x28。
    与 index.html 中 binarize / segment / normalizeChar 的几何逻辑一致。
    """
    big = np.repeat(np.repeat(pick, 3, axis=0), 3, axis=1)
    ink = (big >= 128).astype(np.float32)
    ys, xs = np.nonzero(ink)
    if len(ys) == 0:
        return np.zeros(784, dtype=np.float32)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    bw, bh = x1 - x0, y1 - y0
    s = 20.0 / max(bw, bh)
    nw, nh = max(1, round(bw * s)), max(1, round(bh * s))
    sy = np.minimum((np.arange(nh) / s).astype(int), bh - 1)
    sx = np.minimum((np.arange(nw) / s).astype(int), bw - 1)
    small = ink[y0 + sy[:, None], x0 + sx[None, :]]
    tot = small.sum()
    if tot <= 0:
        return np.zeros(784, dtype=np.float32)
    cx = (small.sum(axis=0) * np.arange(nw)).sum() / tot
    cy = (small.sum(axis=1) * np.arange(nh)).sum() / tot
    dy = np.round(np.arange(nh) + 14 - cy).astype(int)
    dx = np.round(np.arange(nw) + 14 - cx).astype(int)
    my, mx = (dy >= 0) & (dy < 28), (dx >= 0) & (dx < 28)
    out = np.zeros((28, 28), dtype=np.float32)
    out[np.ix_(dy[my], dx[mx])] = small[np.ix_(np.arange(nh)[my], np.arange(nw)[mx])]
    return out.reshape(784)


def make_sample():
    """从真实测试集抽清晰字符，拼成一张白底黑字的手写图片作为体验示例。

    候选样本先用训练好的模型过一遍，只挑「预测正确且置信度最高」的那张，
    避免演示时撞上 L/I、O/0 这类本来就易混淆的潦草样本。
    样本仍是真实测试集图片，没有任何合成或绘制。
    """
    rng = np.random.default_rng(1234)
    prob, labels = model_weights()
    m = np.load(os.path.join(DATA, "mnist.npz"))
    xm, ym = m["x_test"], m["y_test"]
    xe = load_idx_images(os.path.join(DATA, "emnist-letters-test-images-idx3-ubyte.gz"), True)
    ye = load_idx_labels(os.path.join(DATA, "emnist-letters-test-labels-idx1-ubyte.gz"))

    tiles = []
    for ch in SAMPLE_TEXT:
        pool = xm[ym == int(ch)] if ch.isdigit() else xe[ye == (ord(ch) - ord("A") + 1)]
        cand = rng.choice(len(pool), min(300, len(pool)), replace=False)
        # 用「前端归一化后」的向量来挑样本，保证浏览器里也能走通
        X = np.stack([frontend_like(pool[c]) for c in cand])
        p = prob(X)
        cls = labels.index(ch)
        conf = p[:, cls]
        ok = p.argmax(axis=1) == cls
        best = int(np.argmax(np.where(ok, conf, -1.0))) if ok.any() else int(np.argmax(conf))
        # 训练集是黑底白字；示例图做成用户常见的白底黑字
        tiles.append(255 - pool[cand[best]])

    cw = 28 * SCALE
    gap = GAP * SCALE
    pad = 12
    W = len(tiles) * cw + (len(tiles) - 1) * gap + 2 * pad
    H = cw + 2 * pad
    canvas = np.full((H, W), 255, dtype=np.uint8)
    for i, t in enumerate(tiles):
        big = np.repeat(np.repeat(t, SCALE, axis=0), SCALE, axis=1)
        x = pad + i * (cw + gap)
        canvas[pad:pad + cw, x:x + cw] = big
    return base64.b64encode(png_bytes(canvas)).decode("ascii")


def curve_svg(curve, w=680, h=210):
    """把训练曲线画成 SVG 折线（避免任何图表库依赖）。"""
    import html as htmlmod
    pad_l, pad_r, pad_t, pad_b = 48, 48, 16, 30
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    xs = [c["epoch"] for c in curve]
    acc = [c["val_acc"] for c in curve]
    tr = [c["train_acc"] for c in curve]
    lo, hi = 0.5, 1.0

    def X(i):
        return pad_l + (xs[i] - xs[0]) / max(1, (xs[-1] - xs[0])) * iw

    def Y(v):
        return pad_t + (hi - v) / (hi - lo) * ih

    def poly(vals, color, dash=""):
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="2.4" stroke-linejoin="round"{d}/>')

    grid = []
    for v in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        y = Y(v)
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" '
                    f'stroke="#e2e8f0" stroke-width="1"/>')
        grid.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" '
                    f'font-size="11" fill="#64748b">{v:.1f}</text>')
    for e in [1, 6, 12, 18]:
        if e <= xs[-1]:
            x = pad_l + (e - xs[0]) / max(1, (xs[-1] - xs[0])) * iw
            grid.append(f'<text x="{x:.1f}" y="{h-8}" text-anchor="middle" '
                        f'font-size="11" fill="#64748b">{e}</text>')
    last = curve[-1]
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" '
            f'style="max-width:{w}px" role="img" aria-label="训练准确率曲线">'
            + "".join(grid)
            + poly(tr, "#94a3b8", "5,4") + poly(acc, "#4f46e5")
            + f'<circle cx="{X(len(acc)-1):.1f}" cy="{Y(acc[-1]):.1f}" r="4" fill="#4f46e5"/>'
            + f'<text x="{X(len(acc)-1)-6:.1f}" y="{Y(acc[-1])-10:.1f}" '
            f'text-anchor="end" font-size="12" font-weight="600" fill="#4f46e5">'
            f'{last["val_acc"]*100:.1f}%</text>'
            + '</svg>')


TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>字迹识别 · 上传图片，返回文字 | cxl</title>
<style>
:root{--bg:#ffffff;--soft:#f8fafc;--line:#e2e8f0;--ink:#0f172a;--mut:#64748b;
--brand:#4f46e5;--brand-soft:#eef2ff;--ok:#0f766e;--warm:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
line-height:1.75;-webkit-font-smoothing:antialiased}
.wrap{max-width:960px;margin:0 auto;padding:0 24px}
a{color:var(--brand);text-decoration:none}a:hover{text-decoration:underline}
nav{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.92);
backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
nav .wrap{display:flex;gap:22px;align-items:center;height:54px;overflow-x:auto}
nav b{font-size:15px;letter-spacing:.02em}
nav a{font-size:13px;color:var(--mut);white-space:nowrap}
nav a:hover{color:var(--brand);text-decoration:none}
header{padding:64px 0 34px;border-bottom:1px solid var(--line);
background:linear-gradient(180deg,#eef2ff 0%,#fff 100%)}
h1{font-size:38px;line-height:1.25;margin:0 0 14px;letter-spacing:-.02em}
header p{font-size:17px;color:var(--mut);margin:0;max-width:700px}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin-top:22px}
.tag{font-size:12px;padding:5px 11px;border-radius:20px;background:#fff;
border:1px solid var(--line);color:var(--mut)}
section{padding:48px 0;border-bottom:1px solid var(--line)}
h2{font-size:25px;margin:0 0 8px;letter-spacing:-.01em}
h2 .num{color:var(--brand);font-size:14px;font-weight:700;margin-right:10px;
font-variant-numeric:tabular-nums}
.sub{color:var(--mut);font-size:14px;margin:0 0 24px}
h3{font-size:17px;margin:26px 0 10px}
p{margin:0 0 14px}
.card{border:1px solid var(--line);border-radius:14px;background:var(--soft);padding:20px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
@media(max-width:720px){.grid2,.grid3{grid-template-columns:1fr}h1{font-size:30px}}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin:14px 0}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:600;background:var(--soft)}
code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace}
code{background:var(--brand-soft);padding:2px 6px;border-radius:5px;font-size:12.5px;color:#3730a3}
pre{background:#0f172a;color:#e2e8f0;padding:18px;border-radius:12px;overflow-x:auto;
font-size:12.5px;line-height:1.65;margin:12px 0}
pre code{background:none;color:inherit;padding:0;font-size:inherit}
.note{border-left:3px solid var(--warm);background:#fffbeb;padding:14px 18px;
border-radius:0 10px 10px 0;font-size:14px;margin:16px 0}
.good{border-left:3px solid var(--ok);background:#f0fdfa;padding:14px 18px;
border-radius:0 10px 10px 0;font-size:14px;margin:16px 0}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;
border:0;border-radius:10px;background:var(--brand);color:#fff;font-size:14px;
font-weight:600;padding:11px 20px;cursor:pointer;transition:.15s}
.btn:hover{background:#4338ca}.btn:disabled{opacity:.5;cursor:not-allowed}
.btn.ghost{background:#fff;color:var(--brand);border:1px solid var(--line)}
.btn.ghost:hover{background:var(--brand-soft)}
.drop{border:2px dashed #c7d2fe;border-radius:14px;background:var(--soft);
padding:30px 20px;text-align:center;cursor:pointer;transition:.15s}
.drop:hover,.drop.over{background:var(--brand-soft);border-color:var(--brand)}
.drop .big{font-size:15px;font-weight:600;margin-bottom:5px}
.drop .small{font-size:13px;color:var(--mut)}
.ctrl{display:flex;gap:16px;flex-wrap:wrap;align-items:center;margin:18px 0}
.ctrl label{font-size:13px;color:var(--mut);display:flex;gap:7px;align-items:center}
select,input[type=range]{accent-color:var(--brand)}
select{border:1px solid var(--line);border-radius:8px;padding:6px 9px;
background:#fff;font-size:13px;color:var(--ink)}
.result{margin-top:20px;display:none}
.result.show{display:block}
.out{font-size:34px;font-weight:700;letter-spacing:.14em;word-break:break-all;
font-family:ui-monospace,Consolas,monospace;color:var(--brand);
background:var(--brand-soft);padding:18px 20px;border-radius:12px;min-height:76px}
.meta{font-size:12.5px;color:var(--mut);margin-top:10px}
canvas{max-width:100%;border-radius:10px;border:1px solid var(--line);background:#fff;display:block}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.chip{border:1px solid var(--line);border-radius:10px;background:#fff;padding:8px;
text-align:center;min-width:62px}
.chip canvas{width:48px;height:48px;border:0;margin:0 auto 4px;image-rendering:pixelated}
.chip .lab{font-family:ui-monospace,Consolas,monospace;font-size:17px;font-weight:700}
.chip .cf{font-size:10.5px;color:var(--mut)}
.flow{display:flex;gap:8px;flex-wrap:wrap;align-items:stretch;margin:20px 0}
.step{flex:1;min-width:120px;border:1px solid var(--line);border-radius:10px;
background:#fff;padding:13px 12px;font-size:12.5px}
.step b{display:block;color:var(--brand);font-size:12px;margin-bottom:4px}
.step span{color:var(--mut)}
.kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}
@media(max-width:720px){.kpi{grid-template-columns:1fr 1fr}}
.kpi div{border:1px solid var(--line);border-radius:11px;padding:14px;background:var(--soft)}
.kpi b{display:block;font-size:24px;color:var(--brand);font-variant-numeric:tabular-nums}
.kpi span{font-size:12px;color:var(--mut)}
.legend{font-size:12.5px;color:var(--mut);display:flex;gap:18px;margin-top:8px}
.legend i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:5px}
.bars{display:grid;grid-template-columns:repeat(18,1fr);gap:3px;align-items:end;height:74px;margin:12px 0}
.bars i{background:#c7d2fe;border-radius:2px 2px 0 0;display:block}
.bars i.hi{background:var(--brand)}
footer{padding:34px 0 60px;color:var(--mut);font-size:13px}
.src{font-size:12px;color:var(--mut);word-break:break-all}
.hidden{display:none}
</style>
</head>
<body>
<nav><div class="wrap"><b>✍️ 字迹识别</b>
<a href="#demo">在线识别</a><a href="#pipeline">处理流程</a><a href="#model">模型与训练</a>
<a href="#resources">GitHub 资源</a><a href="#impl">实现过程</a><a href="#limits">局限</a></div></nav>

<header><div class="wrap">
<h1>上传一张手写图片，<br>在浏览器里认出它写了什么</h1>
<p>不用后端、不用 API Key、不上传任何数据到服务器。图像预处理、字符切分和神经网络推理全部在你自己的浏览器里完成。</p>
<div class="tags"><span class="tag">纯前端推理</span><span class="tag">MNIST + EMNIST 真实数据</span>
<span class="tag">手写 MLP / NumPy 训练</span><span class="tag">36 类：0-9 + A-Z</span>
<span class="tag">单文件 · 零依赖 · 可离线</span></div>
</div></header>

<section id="demo"><div class="wrap">
<h2><span class="num">01</span>在线识别器</h2>
<p class="sub">选一张白底黑字（或黑底白字）的手写图片。没有素材？点「加载示例」用真实手写样本试试。</p>

<div class="drop" id="drop">
  <div class="big">点击选择图片，或拖到这里</div>
  <div class="small">支持 PNG / JPG / WebP；单行文字效果最好，字符之间请留一点空隙</div>
</div>
<input type="file" id="file" accept="image/*" class="hidden">
<div class="ctrl">
  <button class="btn" id="run" disabled>开始识别</button>
  <button class="btn ghost" id="sample">加载示例</button>
  <label>二值化
    <select id="thmode">
      <option value="otsu">自动（Otsu）</option>
      <option value="manual">手动</option>
    </select>
  </label>
  <label id="thbox" class="hidden">阈值 <input type="range" id="thval" min="40" max="220" value="128"><span id="thnum">128</span></label>
  <label>最小字宽 <input type="range" id="minw" min="2" max="20" value="4"><span id="minwnum">4</span>px</label>
</div>

<div class="grid2">
  <div><h3>原图 / 分割框</h3><canvas id="cvBox" width="900" height="200"></canvas></div>
  <div><h3>二值化后的笔画</h3><canvas id="cvBin" width="900" height="200"></canvas></div>
</div>

<div class="result" id="result">
  <h3>识别结果</h3>
  <div class="out" id="outText">—</div>
  <div class="meta" id="outMeta"></div>
  <div class="chips" id="chips"></div>
</div>
</div></section>

<section id="pipeline"><div class="wrap">
<h2><span class="num">02</span>一张图片经历了什么</h2>
<p class="sub">完整链路都在浏览器里，没有任何一次网络请求。</p>
<div class="flow">
<div class="step"><b>① 载入</b><span>画到 Canvas，最长边缩到 1600px，取 RGB 灰度</span></div>
<div class="step"><b>② 二值化</b><span>Otsu 自动求阈值；自动判断底色并统一成「笔画=1」</span></div>
<div class="step"><b>③ 切分</b><span>垂直投影找连续笔画区间，过滤噪点、合并碎裂字符</span></div>
<div class="step"><b>④ 归一化</b><span>裁边 → 等比缩到 20×20 → 质心居中放进 28×28</span></div>
<div class="step"><b>⑤ 推理</b><span>784→256→36 全连接，ReLU + Softmax</span></div>
<div class="step"><b>⑥ 输出</b><span>拼接文字，附逐字符置信度与可视化</span></div>
</div>
<div class="note"><b>为什么必须做归一化：</b>训练集是 28×28、笔画居中且按质心对齐的手写图。
直接把任意尺寸的原图送进网络，等于让模型去认它从没见过的分布。第 ④ 步把用户图片「翻译成」训练时的样子，是整个链路里最影响准确率的一步。</div>
<h3>核心公式</h3>
<pre><code>h = ReLU(x · W₁ + b₁)        x ∈ ℝ⁷⁸⁴, W₁ ∈ ℝ⁷⁸⁴ˣ²⁵⁶
logits = h · W₂ + b₂         W₂ ∈ ℝ²⁵⁶ˣ³⁶
P(c | x) = softmax(logits)   36 类 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"</code></pre>
</div></section>

<section id="model"><div class="wrap">
<h2><span class="num">03</span>模型与训练结果</h2>
<p class="sub">纯 NumPy 手写前向/反向传播 + Adam，没有用任何深度学习框架。</p>
<div class="kpi" id="kpi"></div>
<div class="card">
  <h3 style="margin-top:0">训练曲线</h3>
  __CURVE_SVG__
  <div class="legend"><span><i style="background:#4f46e5"></i>验证集准确率</span>
  <span><i style="background:#94a3b8"></i>训练集准确率</span>
  <span style="margin-left:auto">横轴：epoch</span></div>
</div>
<div class="grid2" style="margin-top:16px">
  <div class="card"><h3 style="margin-top:0">网络结构</h3>
  <svg viewBox="0 0 420 210" width="100%" role="img" aria-label="MLP 网络结构图">
    <g stroke="#cbd5e1" stroke-width="1">
      <line x1="95" y1="60" x2="200" y2="55"/><line x1="95" y1="60" x2="200" y2="105"/>
      <line x1="95" y1="105" x2="200" y2="55"/><line x1="95" y1="105" x2="200" y2="155"/>
      <line x1="95" y1="150" x2="200" y2="105"/><line x1="95" y1="150" x2="200" y2="155"/>
      <line x1="215" y1="55" x2="320" y2="70"/><line x1="215" y1="105" x2="320" y2="105"/>
      <line x1="215" y1="155" x2="320" y2="140"/>
    </g>
    <g fill="#eef2ff" stroke="#4f46e5" stroke-width="1.6">
      <circle cx="88" cy="60" r="13"/><circle cx="88" cy="105" r="13"/><circle cx="88" cy="150" r="13"/>
      <circle cx="207" cy="55" r="15"/><circle cx="207" cy="105" r="15"/><circle cx="207" cy="155" r="15"/>
      <circle cx="328" cy="70" r="13"/><circle cx="328" cy="105" r="13"/><circle cx="328" cy="140" r="13"/>
    </g>
    <g font-size="11" fill="#64748b" text-anchor="middle">
      <text x="88" y="190">输入 784</text><text x="207" y="190">隐藏 256 · ReLU</text>
      <text x="328" y="190">输出 36 · Softmax</text>
      <text x="88" y="35" font-size="10">⋮</text><text x="207" y="35" font-size="10">⋮</text>
    </g>
  </svg>
  <p style="font-size:13px;color:var(--mut);margin:0">权重以 base64 编码的 float32 内嵌在本页，JS 用 <code>atob</code> 解码成 <code>Float32Array</code> 直接做矩阵乘法。</p>
  </div>
  <div class="card"><h3 style="margin-top:0">分类别准确率（验证集）</h3>
    <div class="bars" id="bars"></div>
    <p style="font-size:12.5px;color:var(--mut);margin:0" id="barNote"></p>
    <h3>最容易混淆的类对</h3>
    <div id="conf" style="font-size:13px"></div>
  </div>
</div>
</div></section>

<section id="resources"><div class="wrap">
<h2><span class="num">04</span>GitHub 资源调研</h2>
<p class="sub">这一步是真做的：用 GitHub REST API 搜了 4700+ 个手写识别仓库，逐个核对文件树和文件大小，选能真正拿到手、能在静态页里跑起来的。</p>
<table>
<thead><tr><th style="width:30%">资源</th><th style="width:20%">类型</th><th>结论</th></tr></thead>
<tbody>
<tr><td><a href="https://github.com/akshaybahadur21/Alphabet-Recognition-EMNIST">Alphabet-Recognition-EMNIST</a> ★71</td><td>EMNIST Letters 原始 gzip</td><td><b>采用</b>。含 124,800 张训练图 + 20,800 张测试图（28×28，A–Z）。通过 Git Blob API 精确取回 4 个 idx 文件。</td></tr>
<tr><td><a href="https://github.com/opencv/opencv_zoo">opencv_zoo · text_recognition_crnn</a></td><td>中文 CRNN ONNX 模型</td><td><b>未采用</b>。仓库内 .onnx 全是 133 字节 LFS 指针；实测可经 <code>media.githubusercontent.com/media/...</code> 取到 18.4 MB 真模型，但需 onnxruntime-web + wasm + 文本检测 + CTC 解码，静态页离线化代价过高。</td></tr>
<tr><td><a href="https://github.com/gugray/HanziLookupJS">HanziLookupJS</a> ★182</td><td>纯 JS 中文手写识别</td><td><b>未采用</b>。数据 (<code>mmah.json</code> 827 KB) 是笔画模板，输入需要<strong>笔迹坐标</strong>，而需求是「上传图片」，位图反推笔画不可靠。</td></tr>
<tr><td><a href="https://github.com/shubhammor0403/EMNIST">shubhammor0403/EMNIST</a></td><td>预训练 Keras 模型 (model.h5)</td><td><b>参考</b>。有 13 MB 权重与字符分割 notebook，但为 Keras/TF 格式，无法零依赖塞进单文件，故改为自行训练后导出裸权重。</td></tr>
<tr><td><a href="https://github.com/anandhkishan/Handwritten-Character-Recognition-using-CNN">Handwritten-Character-Recognition-using-CNN</a></td><td>emnist-balanced.mat (44 MB)</td><td><b>参考</b>。含 47 类平衡数据，但 79 MB 的 TF1 checkpoint 不便复用；其字符切分思路被借鉴。</td></tr>
<tr><td>Keras 官方 MNIST<br><span class="src">storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz</span></td><td>MNIST 0–9</td><td><b>采用</b>。60,000 训练 / 10,000 测试，补齐数字类，与 EMNIST 合成 36 类。</td></tr>
</tbody></table>
<div class="note"><b>环境上的坑：</b>本机 <code>github.com</code> 与 <code>raw.githubusercontent.com</code> 被网络策略拦截（超时），但 <code>api.github.com</code>、<code>codeload.github.com</code>、<code>media.githubusercontent.com</code> 可达。所以数据集走 Git Blob API 下载，发布走 contents API 提交，全程没有用 <code>git push</code>。</div>
</div></section>

<section id="impl"><div class="wrap">
<h2><span class="num">05</span>实现过程</h2>
<p class="sub">从找数据到上线，一共七步。每一步的源码都放在这个仓库里。</p>

<h3>① 取数据</h3>
<p><code>download_data.py</code> 调 GitHub Blob API 拿 EMNIST 的 4 个 idx-gzip，再下载 Keras MNIST。IDX 格式解析靠 <code>struct.unpack('&gt;IIII', raw[:16])</code>。</p>

<h3>② 修正朝向（最容易翻车的一步）</h3>
<p>EMNIST 源自 NIST 数据，原图是<strong>横躺</strong>的。把样本打成 ASCII 图核对后确认必须做 <code>transpose(0,2,1)</code>，否则训练出来的模型认的是旋转 90° 的字母，对用户上传的正常图片完全失效。</p>
<pre><code>xe_tr = xe_tr.transpose(0, 2, 1)   # EMNIST 官方数据的必要修正
x = np.concatenate([xm_tr, xe_tr]).astype(np.float32) / 255.0
y = np.concatenate([ym_tr, ye_tr.astype(np.int64) + 9])  # 字母 1-26 -> 类别 10-35</code></pre>

<h3>③ 平衡采样 + 数据增强</h3>
<p>EMNIST 有 26 个字母共 12.5 万张，MNIST 只有 10 类 6 万张，直接混合会让数字被淹没。每类固定取 4000 张训练、800 张验证，得到 144,000 / 28,800 的平衡集。训练时对每张图随机平移 ±2 像素，模拟用户图片切分后的居中误差。</p>

<h3>④ 手写训练</h3>
<p><code>train_hwr.py</code> 里前向、反向、Adam、交叉熵全是 NumPy 矩阵运算：<code>dl = (softmax(out) - onehot) / batch</code>，链式回传到 W₁/W₂。18 个 epoch，约一分半跑完。</p>
<pre><code>z1, h, out = xb @ W1 + b1, None, None
h = np.maximum(0, z1); p = softmax(h @ W2 + b2)
dl = (p - eye[yb]) / bs
dW2, db2 = h.T @ dl, dl.sum(0)
dz1 = (dl @ W2.T) * (z1 &gt; 0)
dW1, db1 = xb.T @ dz1, dz1.sum(0)
opt.step([dW1, db1, dW2, db2])</code></pre>

<h3>⑤ 导出权重</h3>
<p>约 21 万个 float32 参数，直接写 JSON 文本会膨胀到 3 MB+。改成 <code>base64(np.asarray(w, '&lt;f4').tobytes())</code>，840 KB → 1.1 MB，浏览器 <code>atob</code> + <code>DataView</code> 还原成 <code>Float32Array</code>，无需任何解析库。</p>

<h3>⑥ 浏览器端图像处理与推理</h3>
<p>这是工作量最大的一块：<code>Otsu</code> 求阈值、自动判断底色、垂直投影切字、去噪与合并碎块、等比缩放 + 质心居中到 28×28，最后按行主序做两次矩阵乘。</p>
<pre><code>function predict(x){                 // x: Float32Array(784), 0..1, 笔画=1
  const h = new Float32Array(256);
  for(let j=0;j&lt;256;j++){
    let s=b1[j];
    for(let i=0;i&lt;784;i++) s += x[i]*W1[i*256+j];
    h[j] = s&gt;0 ? s : 0;             // ReLU
  }
  const o = new Float32Array(36);
  for(let k=0;k&lt;36;k++){
    let s=b2[k];
    for(let j=0;j&lt;256;j++) s += h[j]*W2[j*36+k];
    o[k]=s;
  }
  return softmax(o);                // 取 top1 与置信度
}</code></pre>

<h3>⑦ 单文件打包与上线</h3>
<p><code>build_html.py</code> 把权重、训练曲线 SVG、示例图和全部文档塞进一个 HTML。示例图是从测试集里挑「模型高置信度认对」的清晰字符拼成的（PNG 用标准库 zlib 编码），目的是让用户能立刻走通一次完整流程——它不是评估集，不能代表准确率，真实指标看第 03 节。页面无 CDN、无 fetch、无后端，双击本地文件也能用；再经 GitHub REST API 提交到 <code>eaj35.github.io/handwriting/</code>。</p>
<div class="good"><b>隐私：</b>你的图片从头到尾没有离开过浏览器。这个页面不发起任何网络请求（可以打开开发者工具的 Network 面板确认）。</div>
</div></section>

<section id="limits"><div class="wrap">
<h2><span class="num">06</span>能力边界与诚实声明</h2>
<div class="note"><b>这是一个教学/演示级识别器，不是通用 OCR。</b>请按下面的边界使用：</div>
<table><thead><tr><th style="width:26%">限制</th><th>原因</th></tr></thead><tbody>
<tr><td>只认 36 类</td><td>0–9 与大写 A–Z。不识别汉字、小写字母单独形态、标点。EMNIST Letters 把大小写合并为 26 类，所以输出统一大写。</td></tr>
<tr><td>偏好单行、字符分离</td><td>切分靠垂直投影。连笔字会粘成一个字符，<code>i</code>/<code>j</code> 的点可能被切成两块。多行文本只做基础行投影。</td></tr>
<tr><td>单字符分类，非序列模型</td><td>没有 CTC / 语言模型，不会用上下文纠错。实测最易混淆 <code>L↔I</code>、<code>G↔Q</code>、<code>O↔0</code>、<code>5↔S</code>；这些在单字符层面本来就长得像，模型不会用「HELLO」这样的词上下文把它们改回来。</td></tr>
<tr><td>数据集固有偏差</td><td>MNIST/EMNIST 采集自特定人群与表格，笔迹风格、笔宽、光照都有限；真实手机拍摄的倾斜、阴影、背景纹理会明显降低准确率。</td></tr>
<tr><td>不用于任何决策</td><td>不可用于身份鉴别、笔迹鉴定、考试阅卷、票据/合同识别等严肃场景。</td></tr>
</tbody></table>
<p style="margin-top:20px;font-size:14px;color:var(--mut)">要继续提升，可行的下一步：换成 CNN 或 CRNN+CTC、引入中文手写数据集（CASIA-HWDB）、加语言模型纠错，或用 onnxruntime-web 加载 opencv_zoo 的中文 CRNN。本页记录了当时的取舍，方便以后接着做。</p>
</div></section>

<footer><div class="wrap">
<div>✍️ 字迹识别 · 从 GitHub 资源调研到浏览器内推理的完整实践</div>
<div style="margin-top:6px">数据与模型来源见第 04 节 · 源码：<a href="https://github.com/eaj35/eaj35.github.io/tree/main/handwriting">eaj35.github.io/handwriting</a></div>
<div style="margin-top:6px">© 2026 cxl · 本站为个人网站，静态托管于 GitHub Pages</div>
</div></footer>

<script id="payload" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const P = JSON.parse(document.getElementById('payload').textContent);
const M = P.model, LABELS = M.meta.labels, NC = LABELS.length;

function decodeF32(s){
  const bin = atob(s), buf = new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) buf[i]=bin.charCodeAt(i);
  return new Float32Array(buf.buffer);
}
const W1=decodeF32(M.W1), b1=decodeF32(M.b1), W2=decodeF32(M.W2), b2=decodeF32(M.b2);
const HID = M.shapes.W1[1];

function predict(x){
  const h=new Float32Array(HID);
  for(let j=0;j<HID;j++){
    let s=b1[j];
    for(let i=0;i<784;i++) s+=x[i]*W1[i*HID+j];
    h[j]= s>0?s:0;
  }
  const o=new Float32Array(NC);
  for(let k=0;k<NC;k++){
    let s=b2[k];
    for(let j=0;j<HID;j++) s+=h[j]*W2[j*NC+k];
    o[k]=s;
  }
  let mx=-Infinity; for(const v of o) if(v>mx) mx=v;
  let sum=0; for(let k=0;k<NC;k++){o[k]=Math.exp(o[k]-mx);sum+=o[k];}
  const probs=Array.from(o,v=>v/sum);
  const order=probs.map((p,k)=>[p,k]).sort((a,b)=>b[0]-a[0]);
  return {top:order.slice(0,3).map(([p,k])=>({ch:LABELS[k],p})), probs};
}

// ---------- 图像处理 ----------
let SRC=null;             // {w,h,gray:Uint8Array}
let lastBoxes=[];

function toGray(img){
  const max=1600, s=Math.min(1,max/Math.max(img.width,img.height));
  const w=Math.max(1,Math.round(img.width*s)), h=Math.max(1,Math.round(img.height*s));
  const c=document.createElement('canvas'); c.width=w;c.height=h;
  const g=c.getContext('2d',{willReadFrequently:true}); g.drawImage(img,0,0,w,h);
  const d=g.getImageData(0,0,w,h).data, gray=new Uint8Array(w*h);
  for(let i=0;i<w*h;i++) gray[i]=(d[i*4]*0.299+d[i*4+1]*0.587+d[i*4+2]*0.114)|0;
  return {w,h,gray,canvas:c};
}

function otsu(gray){
  const hist=new Int32Array(256);
  for(const v of gray) hist[v]++;
  const n=gray.length;
  let sum=0; for(let t=0;t<256;t++) sum+=t*hist[t];
  let wB=0,sumB=0,best=0,th=128;
  for(let t=0;t<256;t++){
    wB+=hist[t]; if(!wB) continue;
    const wF=n-wB; if(!wF) break;
    sumB+=t*hist[t];
    const mB=sumB/wB, mF=(sum-sumB)/wF, d=mB-mF;
    const v=wB*wF*d*d;
    if(v>best){best=v;th=t;}
  }
  return th;
}

function binarize(src,mode,manual){
  const {w,h,gray}=src, n=w*h;
  const th = mode==='otsu'?otsu(gray):manual;
  // 判断底色：四角采样均值偏暗 => 黑底白字
  let corners=0,cnt=0;
  for(const [x,y] of [[2,2],[w-3,2],[2,h-3],[w-3,h-3]]){
    if(x>=0&&y>=0&&x<w&&y<h){corners+=gray[y*w+x];cnt++;}
  }
  const darkBg = cnt>0 && corners/cnt < th;
  const ink=new Uint8Array(n);
  for(let i=0;i<n;i++) ink[i] = darkBg ? (gray[i]>th?1:0) : (gray[i]<th?1:0);
  return {ink,th,darkBg};
}

function segment(ink,w,h,minW){
  const col=new Int32Array(w);
  for(let y=0;y<h;y++) for(let x=0;x<w;x++) col[x]+=ink[y*w+x];
  // 垂直投影切列
  let runs=[],st=-1;
  for(let x=0;x<=w;x++){
    const on = x<w && col[x]>0;
    if(on&&st<0) st=x;
    if(!on&&st>=0){ runs.push([st,x]); st=-1; }
  }
  runs=runs.filter(([a,b])=>b-a>=minW);
  // 合并间距过小的碎块（如 i 的点、断裂笔画）
  if(runs.length>1){
    const widths=runs.map(r=>r[1]-r[0]);
    const med=widths.slice().sort((a,b)=>a-b)[Math.floor(widths.length/2)];
    const gapLim=Math.max(2,Math.round(med*0.32));
    const merged=[runs[0].slice()];
    for(let i=1;i<runs.length;i++){
      const prev=merged[merged.length-1], cur=runs[i];
      if(cur[0]-prev[1]<=gapLim) prev[1]=cur[1];
      else merged.push(cur.slice());
    }
    runs=merged;
  }
  // 每个字符的上下边界
  return runs.map(([x0,x1])=>{
    let y0=h,y1=0;
    for(let y=0;y<h;y++){let any=false;
      for(let x=x0;x<x1;x++) if(ink[y*w+x]){any=true;break;}
      if(any){if(y<y0)y0=y;if(y>y1)y1=y;}
    }
    if(y1<y0){y0=0;y1=h-1;}
    return {x0,y0,x1:x1,y1:y1+1};
  });
}

function normalizeChar(ink,w,box){
  const bw=box.x1-box.x0, bh=box.y1-box.y0;
  // 缩放到最长边 20（等比），再以质心居中放 28x28
  const s=20/Math.max(bw,bh), nw=Math.max(1,Math.round(bw*s)), nh=Math.max(1,Math.round(bh*s));
  const small=new Float32Array(nw*nh);
  for(let y=0;y<nh;y++) for(let x=0;x<nw;x++){
    const sx=box.x0+x/s, sy=box.y0+y/s;
    const x0=Math.floor(sx),y0=Math.floor(sy),fx=sx-x0,fy=sy-y0;
    const at=(xx,yy)=>(xx>=box.x0&&xx<box.x1&&yy>=box.y0&&yy<box.y1)?ink[yy*w+xx]:0;
    small[y*nw+x]=at(x0,y0)*(1-fx)*(1-fy)+at(x0+1,y0)*fx*(1-fy)
                 +at(x0,y0+1)*(1-fx)*fy+at(x0+1,y0+1)*fx*fy;
  }
  // 质心
  let tot=0,cx=0,cy=0;
  for(let y=0;y<nh;y++) for(let x=0;x<nw;x++){const v=small[y*nw+x];tot+=v;cx+=x*v;cy+=y*v;}
  if(tot>0){cx/=tot;cy/=tot;} else {cx=nw/2;cy=nh/2;}
  const out=new Float32Array(784);
  const ox=14-cx, oy=14-cy;
  for(let y=0;y<nh;y++) for(let x=0;x<nw;x++){
    const dx=Math.round(x+ox),dy=Math.round(y+oy);
    if(dx>=0&&dx<28&&dy>=0&&dy<28) out[dy*28+dx]=small[y*nw+x];
  }
  return out;
}

// ---------- 绘制 ----------
function drawSource(){
  const c=document.getElementById('cvBox'), g=c.getContext('2d');
  const s=SRC, scale=Math.min(c.width/s.w, c.height/s.h, 4);
  const dw=s.w*scale, dh=s.h*scale;
  c.height=Math.max(120,Math.round(dh)); c.width=Math.min(900,Math.max(300,Math.round(dw)));
  const sc=Math.min(c.width/s.w,c.height/s.h);
  g.clearRect(0,0,c.width,c.height);
  g.drawImage(s.canvas,0,0,s.w*sc,s.h*sc);
  g.lineWidth=2; g.font='12px ui-monospace,monospace';
  lastBoxes.forEach((b,i)=>{
    g.strokeStyle='#4f46e5';
    g.strokeRect(b.x0*sc,b.y0*sc,(b.x1-b.x0)*sc,(b.y1-b.y0)*sc);
    g.fillStyle='rgba(79,70,229,.85)';
    g.fillRect(b.x0*sc,Math.max(0,b.y0*sc-14),16,14);
    g.fillStyle='#fff'; g.fillText(String(i+1),b.x0*sc+4,Math.max(10,b.y0*sc-3));
  });
}

function drawBin(ink,w,h){
  const c=document.getElementById('cvBin'),g=c.getContext('2d');
  const scale=Math.min(c.width/w,c.height/h,4);
  c.width=Math.min(900,Math.max(300,Math.round(w*scale)));
  c.height=Math.max(120,Math.round(h*scale));
  g.fillStyle='#fff';g.fillRect(0,0,c.width,c.height);
  g.fillStyle='#0f172a';
  const sc=Math.min(c.width/w,c.height/h);
  for(let y=0;y<h;y++) for(let x=0;x<w;x++)
    if(ink[y*w+x]) g.fillRect(x*sc,y*sc,Math.ceil(sc),Math.ceil(sc));
}

function drawChip(canvas,x){
  canvas.width=28;canvas.height=28;
  const g=canvas.getContext('2d'),d=g.createImageData(28,28);
  for(let i=0;i<784;i++){
    const v=Math.max(0,Math.min(255,Math.round(x[i]*255)));
    d.data[i*4]=d.data[i*4+1]=d.data[i*4+2]=v; d.data[i*4+3]=255;
  }
  g.putImageData(d,0,0);
}

function run(){
  if(!SRC) return;
  const t0=performance.now();
  const mode=document.getElementById('thmode').value;
  const manual=+document.getElementById('thval').value;
  const minW=+document.getElementById('minw').value;
  const b=binarize(SRC,mode,manual);
  const boxes=segment(b.ink,SRC.w,SRC.h,minW);
  lastBoxes=boxes; drawSource(); drawBin(b.ink,SRC.w,SRC.h);

  const chars=[];
  boxes.forEach(bx=>{
    const x=normalizeChar(b.ink,SRC.w,bx);
    const r=predict(x);
    chars.push({x,...r});
  });
  const text=chars.map(c=>c.top[0].ch).join('');
  const mean=chars.length?chars.reduce((a,c)=>a+c.top[0].p,0)/chars.length:0;
  const ms=Math.round(performance.now()-t0);

  document.getElementById('result').classList.add('show');
  document.getElementById('outText').textContent=text||'（没有切分出字符，试试调低「最小字宽」或换手动阈值）';
  document.getElementById('outMeta').textContent =
    `切出 ${chars.length} 个字符 · 平均置信度 ${(mean*100).toFixed(1)}% · `+
    `二值化阈值 ${b.th}（${mode==='otsu'?'Otsu 自动':'手动'}，${b.darkBg?'黑底白字':'白底黑字'}）· 前端耗时 ${ms} ms`;
  const box=document.getElementById('chips'); box.innerHTML='';
  chars.forEach((c,i)=>{
    const el=document.createElement('div'); el.className='chip';
    const cv=document.createElement('canvas'); drawChip(cv,c.x);
    const lab=document.createElement('div'); lab.className='lab'; lab.textContent=c.top[0].ch;
    const cf=document.createElement('div'); cf.className='cf';
    cf.textContent=`${(c.top[0].p*100).toFixed(0)}% · ${i+1}`;
    cf.title=`次选: ${c.top.slice(1).map(t=>t.ch+' '+(t.p*100).toFixed(1)+'%').join(', ')}`;
    el.append(cv,lab,cf); box.appendChild(el);
  });
}

function useImage(img){
  SRC=toGray(img);
  document.getElementById('run').disabled=false;
  document.getElementById('result').classList.remove('show');
  lastBoxes=[]; drawSource();
  const c=document.getElementById('cvBin'),g=c.getContext('2d');
  g.clearRect(0,0,c.width,c.height);
  document.getElementById('outMeta').textContent='图片已载入，点「开始识别」运行。';
}

function loadFile(f){
  if(!f) return;
  const url=URL.createObjectURL(f), img=new Image();
  img.onload=()=>{useImage(img);URL.revokeObjectURL(url);};
  img.src=url;
}

// ---------- 事件 ----------
const drop=document.getElementById('drop'),file=document.getElementById('file');
drop.addEventListener('click',()=>file.click());
drop.addEventListener('dragover',e=>{e.preventDefault();drop.classList.add('over');});
drop.addEventListener('dragleave',()=>drop.classList.remove('over'));
drop.addEventListener('drop',e=>{e.preventDefault();drop.classList.remove('over');loadFile(e.dataTransfer.files[0]);});
file.addEventListener('change',e=>loadFile(e.target.files[0]));
document.getElementById('run').addEventListener('click',run);
document.getElementById('sample').addEventListener('click',()=>{
  const img=new Image(); img.onload=()=>useImage(img);
  img.src='data:image/png;base64,'+P.sample;
});
document.getElementById('thmode').addEventListener('change',e=>{
  document.getElementById('thbox').classList.toggle('hidden',e.target.value!=='manual');
});
document.getElementById('thval').addEventListener('input',e=>document.getElementById('thnum').textContent=e.target.value);
document.getElementById('minw').addEventListener('input',e=>document.getElementById('minwnum').textContent=e.target.value);

// ---------- 用真实指标填充页面 ----------
(function(){
  const m=M.metrics, c=M.curve, last=c[c.length-1];
  document.getElementById('kpi').innerHTML=[
    [ (m.val_acc*100).toFixed(1)+'%', '验证集准确率' ],
    [ (m.digit_acc*100).toFixed(1)+'%', '数字 0-9 准确率' ],
    [ (m.letter_acc*100).toFixed(1)+'%', '字母 A-Z 准确率' ],
    [ M.meta.train_size.toLocaleString(), '训练样本数' ]
  ].map(([v,l])=>`<div><b>${v}</b><span>${l}</span></div>`).join('');

  const pc=m.per_class, keys=Object.keys(pc);
  const lo=Math.min(...keys.map(k=>pc[k])), hi=Math.max(...keys.map(k=>pc[k]));
  document.getElementById('bars').innerHTML=keys.map(k=>{
    const v=pc[k], hp=Math.max(6,(v-lo)/Math.max(.001,hi-lo)*66+8);
    return `<i class="${v>0.9?'hi':''}" style="height:${hp}px" title="${k}: ${(v*100).toFixed(1)}%"></i>`;
  }).join('');
  document.getElementById('barNote').textContent=
    `36 类逐类准确率（按 0-9 A-Z 顺序），最低 ${(lo*100).toFixed(1)}%（${keys[keys.map(k=>pc[k]).indexOf(lo)]}），最高 ${(hi*100).toFixed(1)}%（${keys[keys.map(k=>pc[k]).indexOf(hi)]}）`;
  document.getElementById('conf').innerHTML=m.top_confusion.map(t=>
    `<span style="display:inline-block;margin:0 10px 6px 0;font-family:ui-monospace,monospace">`+
    `<b>${t.true}</b> → ${t.pred} <span style="color:var(--mut)">(${t.count})</span></span>`).join('');
})();
</script>
</body>
</html>
"""


def main():
    with open(os.path.join(HERE, "model.json"), encoding="utf-8") as f:
        model = json.load(f)
    payload = {"model": model, "sample": make_sample(),
               "sample_text": SAMPLE_TEXT}
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    blob = blob.replace("</", "<\\/")   # 防止提前闭合 script
    html = (TEMPLATE.replace("__PAYLOAD__", blob)
            .replace("__CURVE_SVG__", curve_svg(model["curve"])))
    out = os.path.join(HERE, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"已生成 {out} ({os.path.getsize(out):,} bytes)")
    print(f"  示例文字: {SAMPLE_TEXT} | 权重 base64: {len(model['W1']):,} chars")
    print(f"  训练曲线点数: {len(model['curve'])} | 验证准确率: {model['metrics']['val_acc']}")


if __name__ == "__main__":
    main()
