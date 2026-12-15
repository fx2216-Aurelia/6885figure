#!/bin/sh
# 按固定提交获取官方 StepCountJITAI 源码并核对校验值。不修改上游文件。
# 用法（在项目根目录）：sh part2_stepcount/scripts/fetch_upstream.sh
set -eu
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/upstream/StepCountJITAI"
COMMIT=1a31610d701e2db1fa4e0ca5221f355c5b2b409e
if [ ! -d "$DEST/.git" ]; then
  git clone --quiet https://github.com/reml-lab/StepCountJITAI.git "$DEST"
fi
git -C "$DEST" checkout --quiet "$COMMIT"
test "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT"
test -z "$(git -C "$DEST" status --porcelain)"
(cd "$DEST" && shasum -a 256 -c "$HERE/upstream/SHA256SUMS")
