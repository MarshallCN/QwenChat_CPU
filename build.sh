#!/usr/bin/env bash
set -euxo pipefail
export PIP_ONLY_BINARY=":all:"        # 强制只装二进制轮子，避免源码编译
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install --no-cache-dir -r requirements.txt