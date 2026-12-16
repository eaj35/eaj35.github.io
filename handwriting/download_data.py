#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 GitHub 开源仓库 + Keras 官方源获取手写字符训练数据。

数据来源（均为公开资源）：
  - EMNIST Letters (A-Z, 124800 张训练图 / 20800 张测试图)
      仓库: https://github.com/akshaybahadur21/Alphabet-Recognition-EMNIST
      文件: gzip/emnist-letters-{train,test}-{images,labels}-idx*-ubyte.gz
  - MNIST (0-9, 60000 张训练图 / 10000 张测试图)
      https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz

本环境无法直连 github.com / raw.githubusercontent.com，
因此通过 api.github.com 的 Git Blob API 精确取回二进制文件。
"""
import base64
import json
import os
import sys
import urllib.request

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
REPO = "akshaybahadur21/Alphabet-Recognition-EMNIST"
API = "https://api.github.com"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

WANT = [
    "gzip/emnist-letters-train-images-idx3-ubyte.gz",
    "gzip/emnist-letters-train-labels-idx1-ubyte.gz",
    "gzip/emnist-letters-test-images-idx3-ubyte.gz",
    "gzip/emnist-letters-test-labels-idx1-ubyte.gz",
]


def get(path):
    req = urllib.request.Request(API + path)
    req.add_header("Accept", "application/vnd.github+json")
    req.add_header("X-GitHub-Api-Version", "2022-11-28")
    if TOKEN:
        req.add_header("Authorization", "Bearer " + TOKEN)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    print("[1/3] 读取仓库文件树 ...")
    tree = get(f"/repos/{REPO}/git/trees/master?recursive=1")
    shas = {t["path"]: t["sha"] for t in tree["tree"] if t["type"] == "blob"}

    print("[2/3] 通过 Blob API 下载 EMNIST Letters ...")
    for name in WANT:
        dest = os.path.join(OUT, os.path.basename(name))
        if os.path.exists(dest) and os.path.getsize(dest) > 1000:
            print(f"      已存在 {os.path.basename(name)} ({os.path.getsize(dest)} bytes)")
            continue
        if name not in shas:
            sys.exit(f"      仓库中找不到 {name}")
        blob = get(f"/repos/{REPO}/git/blobs/{shas[name]}")
        raw = base64.b64decode(blob["content"])
        with open(dest, "wb") as f:
            f.write(raw)
        print(f"      {os.path.basename(name)}: {len(raw)} bytes")

    print("[3/3] 下载 Keras MNIST ...")
    dest = os.path.join(OUT, "mnist.npz")
    if not (os.path.exists(dest) and os.path.getsize(dest) > 1_000_000):
        url = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
        with urllib.request.urlopen(url, timeout=180) as r, open(dest, "wb") as f:
            f.write(r.read())
    print(f"      mnist.npz: {os.path.getsize(dest)} bytes")

    print("\n完成。数据目录:", OUT)
    for f in sorted(os.listdir(OUT)):
        print(f"  {f:<52} {os.path.getsize(os.path.join(OUT, f)):>12} bytes")


if __name__ == "__main__":
    main()
