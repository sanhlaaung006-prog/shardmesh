#!/usr/bin/env bash
# fetch-android-toolchain.sh — (re)download the Android build toolchain.
#
# The toolchain is intentionally NOT stored in the repo/workspace (it is
# ~3 GB and the workspace has a budget). This script restores it; the APK
# build script also auto-fetches anything missing. Tools fetched:
#   - Android NDK r26d        (Rust aarch64-linux-android linker)
#   - Android build-tools 34  (aapt2, d8, zipalign, apksigner)
#   - Android platform 34     (android.jar)
#
# Usage:  bash scripts/fetch-android-toolchain.sh [dir]
#         default dir: ../apk-tools (next to the repo)
set -euo pipefail
TOOLS="${1:-${SHARDMESH_TOOLS:-$(dirname "$0")/../../apk-tools}}"
mkdir -p "$TOOLS"; cd "$TOOLS"
fetch() { [ -f "$2" ] || { echo "Downloading $1"; curl -fsSL -o "$2" "$1"; }; }
fetch "https://dl.google.com/android/repository/build-tools_r34-linux.zip" build-tools.zip
fetch "https://dl.google.com/android/repository/platform-34-ext7_r03.zip" platform.zip
fetch "https://dl.google.com/android/repository/android-ndk-r26d-linux.zip" ndk.zip
[ -d sdk-bt/android-14 ] || unzip -q build-tools.zip -d sdk-bt
[ -d sdk-pl/android-34 ] || unzip -q platform.zip -d sdk-pl
[ -d android-ndk-r26d ] || unzip -q ndk.zip
echo "OK: toolchain ready in $TOOLS"
