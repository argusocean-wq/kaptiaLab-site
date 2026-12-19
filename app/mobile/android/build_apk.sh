#!/usr/bin/env bash
# Build the Local AI Agent dev APK. Requires JDK 17, Android SDK (API 34)
# and Gradle 8.7+ (or open this folder in Android Studio).
set -euo pipefail
cd "$(dirname "$0")"
missing=0
command -v java >/dev/null || { echo "缺少 JDK 17：https://adoptium.net"; missing=1; }
[ -n "${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}" ] || { echo "缺少 Android SDK：設定 ANDROID_HOME，或用 Android Studio 開啟此資料夾"; missing=1; }
command -v gradle >/dev/null || { echo "缺少 Gradle 8.7+：https://gradle.org/install/（或用 Android Studio）"; missing=1; }
[ "$missing" -eq 0 ] || exit 1
gradle :app:assembleDebug
echo "APK: app/build/outputs/apk/debug/app-debug.apk"
