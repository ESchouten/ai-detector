"""Combine the release and preview feeds into the one the desktop app reads.

Each channel keeps its own feed (app-updates, app-preview-updates) as the history the next
release of that channel adds to. The app (and 1.0's Windows launcher) reads the combined
feed in app-update-channels and chooses by the person's preference; 1.0's Macs read the
combined Sparkle feed there.
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

from release_signatures import sign_feed, verify_feed
from updates import SPARKLE, feed_name, fetch_feed, numeric_version, sparkle_signature


def merge_sparkle(current: bytes, other: bytes | None, channel: str) -> bytes:
    tree = ET.fromstring(current)
    target = tree.find("channel")
    for item in target.findall("item"):
        if channel == "preview":
            ET.SubElement(item, f"{{{SPARKLE}}}channel").text = "preview"
    if other:
        for item in ET.fromstring(other).findall("./channel/item"):
            if channel == "stable":
                ET.SubElement(item, f"{{{SPARKLE}}}channel").text = "preview"
            target.append(item)
    ET.register_namespace("sparkle", SPARKLE)
    return ET.tostring(tree, encoding="utf-8", xml_declaration=True)


def merge_velopack(current: bytes, other: bytes | None) -> bytes:
    feed = json.loads(current)
    if other:
        feed["Assets"] += json.loads(other)["Assets"]
    return json.dumps(feed).encode()


def publish(
    output: Path,
    platform: str,
    channel: str,
    feed_url: str,
    build_version: str,
    sdk: Path | None,
) -> None:
    root_url = feed_url.rstrip("/").rsplit("/", 1)[0]
    other_tag = "app-preview-updates" if channel == "stable" else "app-updates"
    destination = output / "channel-updates"
    destination.mkdir(exist_ok=True)
    public_key = os.environ["SPARKLE_PUBLIC_KEY"]

    name = feed_name(platform)
    current = verify_feed((output / name).read_bytes(), public_key, platform)
    other = fetch_feed(f"{root_url}/{other_tag}/{name}")
    other = verify_feed(other, public_key, platform) if other else None
    if other and any(
        numeric_version(asset["BuildVersion"]) >= numeric_version(build_version)
        for asset in json.loads(other)["Assets"]
    ):
        raise ValueError("Build version must advance across both update channels")
    (destination / name).write_bytes(
        sign_feed(
            merge_velopack(current, other),
            os.environ["SPARKLE_PRIVATE_KEY"],
            public_key,
            platform,
        )
    )

    if platform == "macos-arm64":
        # The feed of 1.0's Macs. Verify the other channel's before signing it anew.
        other = fetch_feed(f"{root_url}/{other_tag}/appcast.xml")
        if other:
            other_file = destination / "previous.xml"
            other_file.write_bytes(other)
            sparkle_signature(sdk, other_file, verify=True)
            other_file.unlink()
        merged = destination / "appcast.xml"
        merged.write_bytes(
            merge_sparkle((output / "appcast.xml").read_bytes(), other, channel)
        )
        sparkle_signature(sdk, merged)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("application-dist"))
    parser.add_argument(
        "--platform", choices=["macos-arm64", "windows-x64"], required=True
    )
    parser.add_argument("--channel", choices=["stable", "preview"], required=True)
    parser.add_argument("--feed-url", required=True)
    parser.add_argument("--build-version", required=True)
    parser.add_argument("--sdk", type=Path)
    publish(**vars(parser.parse_args()))
