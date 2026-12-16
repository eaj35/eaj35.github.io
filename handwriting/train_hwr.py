#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""手写字符识别 MLP：纯 NumPy 手写前向/反向传播 + Adam。

数据集（均来自公开资源，见 download_data.py）：
  MNIST 0-9 + EMNIST Letters A-Z  →  36 类
  EMNIST 原图是横置的，必须 transpose 才是正向字母。

输出 handwriting/model.json，权重以 base64 编码的 float32 存储，
供浏览器端 JS 直接解码使用（单文件、零依赖）。
"""
import base64
import gzip
import json
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
LABELS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
N_CLASS = len(LABELS)
HIDDEN = 256
EPOCHS = 18
BATCH = 256
LR = 0.0015
PER_CLASS_TRAIN = 4000
PER_CLASS_TEST = 800
SEED = 20261216

rng = np.random.default_rng(SEED)


def log(*a):
    print(*a, flush=True)


def load_idx_images(path):
    raw = gzip.open(path, "rb").read()
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    assert magic == 2051
    return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(n, rows, cols)


def load_idx_labels(path):
    raw = gzip.open(path, "rb").read()
    magic, n = struct.unpack(">II", raw[:8])
    assert magic == 2049
    return np.frombuffer(raw, dtype=np.uint8, offset=8).copy()


def load_all():
    log("[1/5] 载入数据 ...")
    m = np.load(os.path.join(DATA, "mnist.npz"))
    xm_tr, ym_tr = m["x_train"], m["y_train"]
    xm_te, ym_te = m["x_test"], m["y_test"]

    xe_tr = load_idx_images(os.path.join(DATA, "emnist-letters-train-images-idx3-ubyte.gz"))
    ye_tr = load_idx_labels(os.path.join(DATA, "emnist-letters-train-labels-idx1-ubyte.gz"))
    xe_te = load_idx_images(os.path.join(DATA, "emnist-letters-test-images-idx3-ubyte.gz"))
    ye_te = load_idx_labels(os.path.join(DATA, "emnist-letters-test-labels-idx1-ubyte.gz"))

    # EMNIST 官方数据是横置的：转置后才是正向字母
    xe_tr = xe_tr.transpose(0, 2, 1)
    xe_te = xe_te.transpose(0, 2, 1)

    # 合并标签：MNIST 0-9 -> 0..9；EMNIST 1-26 -> 10..35
    x_tr = np.concatenate([xm_tr, xe_tr], axis=0).astype(np.float32) / 255.0
    y_tr = np.concatenate([ym_tr, ye_tr.astype(np.int64) + 9])
    x_te = np.concatenate([xm_te, xe_te], axis=0).astype(np.float32) / 255.0
    y_te = np.concatenate([ym_te, ye_te.astype(np.int64) + 9])
    log(f"      MNIST {len(xm_tr)}/{len(xm_te)}  EMNIST {len(xe_tr)}/{len(xe_te)}  -> 合并 {len(x_tr)}/{len(x_te)}")

    # 按类别平衡采样，避免 26 个字母淹没 10 个数字
    def balanced(x, y, k):
        xs, ys = [], []
        for c in range(N_CLASS):
            idx = np.flatnonzero(y == c)
            pick = rng.choice(idx, min(k, len(idx)), replace=False)
            xs.append(x[pick]); ys.append(y[pick])
        return np.concatenate(xs), np.concatenate(ys)

    Xtr, Ytr = balanced(x_tr, y_tr, PER_CLASS_TRAIN)
    Xte, Yte = balanced(x_te, y_te, PER_CLASS_TEST)
    log(f"      平衡采样: 训练 {Xtr.shape}  验证 {Xte.shape}")
    return Xtr.reshape(-1, 784), Ytr, Xte.reshape(-1, 784), Yte


def augment(x2d):
    """随机平移 ±2 像素，模拟上传图片分割后的居中误差。"""
    n = len(x2d)
    imgs = x2d.reshape(n, 28, 28)
    pad = np.pad(imgs, ((0, 0), (2, 2), (2, 2)), mode="constant")
    dy = rng.integers(0, 5, size=n)
    dx = rng.integers(0, 5, size=n)
    r = np.arange(28)
    out = pad[np.arange(n)[:, None, None],
              dy[:, None, None] + r[None, :, None],
              dx[:, None, None] + r[None, None, :]]
    return out.reshape(n, 784)


class Adam:
    def __init__(self, params, lr):
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.b1, self.b2, self.eps = 0.9, 0.999, 1e-8

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g * g)
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def forward(x, W1, b1, W2, b2):
    z1 = x @ W1 + b1
    h = np.maximum(0, z1)
    return z1, h, h @ W2 + b2


def accuracy(x, y, W1, b1, W2, b2):
    preds = []
    for i in range(0, len(x), 2048):
        _, _, o = forward(x[i:i + 2048], W1, b1, W2, b2)
        preds.append(o.argmax(axis=1))
    return float((np.concatenate(preds) == y).mean())


def b64(arr):
    return base64.b64encode(np.asarray(arr, dtype="<f4").tobytes()).decode("ascii")


def main():
    t0 = time.time()
    Xtr, Ytr, Xte, Yte = load_all()
    n, d = Xtr.shape

    log("[2/5] 初始化 784-%d-%d 网络 ..." % (HIDDEN, N_CLASS))
    # He 初始化
    W1 = (rng.standard_normal((d, HIDDEN)) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = (rng.standard_normal((HIDDEN, N_CLASS)) * np.sqrt(2.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(N_CLASS, dtype=np.float32)
    opt = Adam([W1, b1, W2, b2], LR)

    eye = np.eye(N_CLASS, dtype=np.float32)
    curve = []
    log("[3/5] 训练 ...")
    for ep in range(1, EPOCHS + 1):
        perm = rng.permutation(n)
        loss_sum = 0.0
        nb = 0
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            xb = augment(Xtr[idx])
            yb = Ytr[idx]
            bs = len(xb)

            z1, h, out = forward(xb, W1, b1, W2, b2)
            p = softmax(out)
            loss = -np.log(np.maximum(1e-9, p[np.arange(bs), yb])).mean()
            loss_sum += loss; nb += 1

            dl = (p - eye[yb]) / bs
            gW2 = h.T @ dl
            gb2 = dl.sum(axis=0)
            dh = dl @ W2.T
            dz1 = dh * (z1 > 0)
            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)
            opt.step([gW1, gb1, gW2, gb2])

        va = accuracy(Xte, Yte, W1, b1, W2, b2)
        ta = accuracy(Xtr[:8000], Ytr[:8000], W1, b1, W2, b2)
        curve.append({"epoch": ep, "loss": round(float(loss_sum / nb), 5),
                      "train_acc": round(ta, 4), "val_acc": round(va, 4)})
        log(f"      epoch {ep:>2}/{EPOCHS}  loss={loss_sum/nb:.4f}  train_acc={ta:.4f}  val_acc={va:.4f}  ({time.time()-t0:.0f}s)")

    log("[4/5] 评估 ...")
    # 分类别准确率
    _, _, o = forward(Xte, W1, b1, W2, b2)
    pred = o.argmax(axis=1)
    per_class = {}
    for c in range(N_CLASS):
        m = Yte == c
        per_class[LABELS[c]] = round(float((pred[m] == c).mean()), 4)
    # 最容易混淆的类别对
    conf = np.zeros((N_CLASS, N_CLASS), dtype=int)
    np.add.at(conf, (Yte, pred), 1)
    pairs = []
    for a in range(N_CLASS):
        for b in range(N_CLASS):
            if a != b and conf[a, b] > 0:
                pairs.append((int(conf[a, b]), LABELS[a], LABELS[b]))
    pairs.sort(reverse=True)
    top_conf = [{"true": a, "pred": b, "count": c} for c, a, b in pairs[:8]]
    final_acc = float((pred == Yte).mean())
    digit_acc = float((pred[Yte < 10] == Yte[Yte < 10]).mean())
    letter_acc = float((pred[Yte >= 10] == Yte[Yte >= 10]).mean())
    log(f"      验证准确率 {final_acc:.4f} (数字 {digit_acc:.4f} / 字母 {letter_acc:.4f})")
    log(f"      最易混淆: {top_conf[:3]}")

    log("[5/5] 导出 model.json ...")
    model = {
        "meta": {
            "task": "手写字符识别（单字符分类）",
            "arch": f"784-{HIDDEN}-{N_CLASS}",
            "activation": "ReLU + Softmax",
            "optimizer": "Adam",
            "loss": "Cross Entropy",
            "epochs": EPOCHS, "batch": BATCH, "lr": LR, "seed": SEED,
            "labels": LABELS,
            "train_size": int(n), "val_size": int(len(Xte)),
            "per_class_train": PER_CLASS_TRAIN,
            "input": "28x28 灰度，黑底白字（笔画=1，背景=0），按行 flatten",
            "preprocess": "x = pixel / 255.0，无均值方差标准化",
            "augmentation": "训练时随机平移 ±2 像素",
            "sources": [
                "MNIST (storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz)",
                "EMNIST Letters via github.com/akshaybahadur21/Alphabet-Recognition-EMNIST",
            ],
        },
        "metrics": {
            "val_acc": round(final_acc, 4),
            "digit_acc": round(digit_acc, 4),
            "letter_acc": round(letter_acc, 4),
            "per_class": per_class,
            "top_confusion": top_conf,
        },
        "curve": curve,
        "W1": b64(W1), "b1": b64(b1), "W2": b64(W2), "b2": b64(b2),
        "shapes": {"W1": [784, HIDDEN], "b1": [HIDDEN],
                   "W2": [HIDDEN, N_CLASS], "b2": [N_CLASS]},
    }
    out = os.path.join(HERE, "model.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False, separators=(",", ":"))
    log(f"      已写出 {out} ({os.path.getsize(out)} bytes), 耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
