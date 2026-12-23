#!/bin/bash
set -euo pipefail

# Sparkle's release tools, for the list that Macs on version 1.0 read (updates.py).
# Verify the pinned upstream archive.
sdk=$1
mkdir -p "$sdk"
curl --fail --location --silent --show-error \
  https://github.com/sparkle-project/Sparkle/releases/download/2.11.1/Sparkle-2.11.1.tar.xz \
  --output "$sdk/Sparkle.tar.xz"
echo "d1ab0b72bb04127d1bc3c530a65521a69399149c772d18937e4b5a18a73ade98  $sdk/Sparkle.tar.xz" | shasum -a 256 --check
tar -xf "$sdk/Sparkle.tar.xz" -C "$sdk"
