#!/usr/bin/env bash
# setup.sh [DIR]  - fetch GNmac-lab's 1.2.0 recipe at the tested commit, apply this repo's patches, and add the
# 1214 tools. Builds nothing and downloads no weights; see README.md for the next steps.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DIR=${1:-$HERE/gnmac-1214}
GNMAC_URL=https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx.git
GNMAC_COMMIT=2ad5741   # "recipe 1.2.0"

[ -e "$DIR" ] && { echo "$DIR exists; remove it or pass another directory" >&2; exit 1; }
git clone -q "$GNMAC_URL" "$DIR"
git -C "$DIR" checkout -q "$GNMAC_COMMIT"
git -C "$DIR" apply --verbose "$HERE/patches/gnmac-1.2.0-to-1214.patch"
git -C "$DIR" apply --verbose "$HERE/patches/fix-split-step-crash.patch"
git -C "$DIR" apply --verbose "$HERE/patches/fix-stale-lookback-lists.patch"
cp "$HERE/tools/download-1214.sh" "$DIR/tools/download-1214.sh"
cp "$HERE/tools/extract_official_nonexpert_local.py" "$DIR/tools/"
chmod +x "$DIR/tools/download-1214.sh"
sed -i "s#^SUMS=.*#SUMS=\${SUMS:-$HERE/checksums}#" "$DIR/tools/download-1214.sh"
echo
echo "Patched recipe ready in $DIR. Next:"
echo "  cd $DIR && cp $HERE/.env.1214.example .env    # set MODELS_DIR (~404 GiB free, NVMe recommended)"
echo "  docker/build.sh                    # builds the GNmac engine image with both fixes"
echo "  tools/download-1214.sh             # downloads, verifies and assembles the 1214 hybrid"
echo "  ./start.sh                         # or the RAM-Engram start in $HERE/tools/ds41-1214-start"
