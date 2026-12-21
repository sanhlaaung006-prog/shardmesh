#!/usr/bin/env bash
# build-android-apk.sh — build ShardMesh Mobile (Android APK) from source.
#
# Produces: apk/ShardMesh-<version>-arm64.apk — WebView shell (Material 3 UI)
# over the on-device Rust engine (libshardmesh.so: engine + protocol + node,
# JNI bridge). Wi-Fi guardrail and permanent device token are native.
#
# Toolchain (fetched into .apk-tools/ next to the repo):
#   - Android NDK r26d (Rust cross-compile linker)
#   - Android build-tools r34 (aapt2, d8, zipalign, apksigner) + platform 34
#   - Rust target aarch64-linux-android (rustup)
#   - JDK (javac, keytool)
#
# Usage:  bash scripts/build-android-apk.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
TOOLS="${SHARDMESH_TOOLS:-$ROOT/../apk-tools}"
VER="$(node -p "require('./package.json').version" 2>/dev/null || echo 0.1)"
OUT="ShardMesh-v${VER}-arm64.apk"

BT_URL="https://dl.google.com/android/repository/build-tools_r34-linux.zip"
PL_URL="https://dl.google.com/android/repository/platform-34-ext7_r03.zip"
NDK_URL="https://dl.google.com/android/repository/android-ndk-r26d-linux.zip"

mkdir -p "$TOOLS"; cd "$TOOLS"
fetch() { [ -f "$2" ] || { echo "Downloading $1"; curl -fsSL -o "$2" "$1"; }; }
fetch "$BT_URL" build-tools.zip
fetch "$PL_URL" platform.zip
fetch "$NDK_URL" ndk.zip
[ -d sdk-bt/android-14 ] || unzip -q build-tools.zip -d sdk-bt
[ -d sdk-pl/android-34 ] || unzip -q platform.zip -d sdk-pl
[ -d android-ndk-r26d ] || unzip -q ndk.zip

BT="$TOOLS/sdk-bt/android-14"
AJ="$TOOLS/sdk-pl/android-34/android.jar"
NDK="$TOOLS/android-ndk-r26d/toolchains/llvm/prebuilt/linux-x86_64"
export JAVA_HOME="${JAVA_HOME:-$(dirname "$(dirname "$(readlink -f "$(which javac)")")")}"
source "$HOME/.cargo/env" 2>/dev/null || true
rustup target add aarch64-linux-android >/dev/null 2>&1 || true

# 1. Rust engine -> libshardmesh.so (arm64)
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$NDK/bin/aarch64-linux-android24-clang"
( cd "$ROOT/rust" && cargo build --release --target aarch64-linux-android -p shardmesh-android )
LIB="$ROOT/rust/target/aarch64-linux-android/release/libshardmesh.so"

# 2. Java -> dex
rm -rf "$TOOLS/classes" "$TOOLS/dexout" "$TOOLS/compiled-res" "$TOOLS/staging"
mkdir -p "$TOOLS/classes" "$TOOLS/dexout" "$TOOLS/compiled-res" "$TOOLS/staging/ui"
javac --release 11 -encoding UTF-8 -cp "$AJ" -d "$TOOLS/classes" \
  "$ROOT"/android/java/io/shardmesh/*.java
"$BT/d8" --release --min-api 24 --output "$TOOLS/dexout" "$TOOLS"/classes/io/shardmesh/*.class

# 3. resources + manifest + UI assets
"$BT/aapt2" compile "$ROOT/android/res/mipmap-xxxhdpi/ic_launcher.png" -o "$TOOLS/compiled-res/"
cp "$ROOT"/web/ui/index.html "$ROOT"/web/ui/ui.css "$ROOT"/web/ui/ui.js "$TOOLS/staging/ui/"
"$BT/aapt2" link -o "$TOOLS/base.apk" -I "$AJ" --manifest "$ROOT/android/AndroidManifest.xml" \
  "$TOOLS"/compiled-res/*.flat -A "$TOOLS/staging" --min-sdk-version 24 --target-sdk-version 34 -0 apk

# 4. package native lib + dex
python3 - "$TOOLS" "$LIB" <<'PY'
import sys, zipfile, shutil
tools, lib = sys.argv[1], sys.argv[2]
shutil.copy(tools + "/base.apk", tools + "/app-unsigned.apk")
z = zipfile.ZipFile(tools + "/app-unsigned.apk", "a", zipfile.ZIP_DEFLATED)
z.write(tools + "/dexout/classes.dex", "classes.dex")
z.write(lib, "lib/arm64-v8a/libshardmesh.so")
z.close()
PY

# 5. align + sign
mkdir -p "$ROOT/apk"
if [ ! -f "$ROOT/apk/shardmesh-sideload.keystore" ]; then
  keytool -genkeypair -keystore "$ROOT/apk/shardmesh-sideload.keystore" \
    -alias shardmesh -keyalg RSA -keysize 2048 -validity 10000 \
    -storepass shardmesh -keypass shardmesh \
    -dname "CN=ShardMesh Mobile, OU=ShardMesh, O=ShardMesh, C=MM"
fi
"$BT/zipalign" -f 4 "$TOOLS/app-unsigned.apk" "$TOOLS/app-aligned.apk"
"$BT/apksigner" sign --ks "$ROOT/apk/shardmesh-sideload.keystore" \
  --ks-pass pass:shardmesh --key-pass pass:shardmesh \
  --out "$ROOT/apk/$OUT" "$TOOLS/app-aligned.apk"

# 6. verify
"$BT/apksigner" verify "$ROOT/apk/$OUT" && echo "signature OK"
( cd "$ROOT/apk" && sha256sum "$OUT" > SHA256SUMS && cat SHA256SUMS )
echo "OK: apk/$OUT"
