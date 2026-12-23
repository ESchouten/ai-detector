#!/bin/bash
set -euo pipefail

# Keep the framework and its release tools together; verify the pinned upstream archive.
sdk=$1
output=$2
mkdir -p "$sdk"
curl --fail --location --silent --show-error \
  https://github.com/sparkle-project/Sparkle/releases/download/2.11.1/Sparkle-2.11.1.tar.xz \
  --output "$sdk/Sparkle.tar.xz"
echo "d1ab0b72bb04127d1bc3c530a65521a69399149c772d18937e4b5a18a73ade98  $sdk/Sparkle.tar.xz" | shasum -a 256 --check
tar -xf "$sdk/Sparkle.tar.xz" -C "$sdk"
xcrun swiftc -parse-as-library -target arm64-apple-macos14.0 \
  -module-cache-path "$sdk/module-cache" -F "$sdk" -framework Sparkle \
  -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
  "$(dirname "$0")/DesktopProcess.swift" "$(dirname "$0")/Launcher.swift" -o "$output"
