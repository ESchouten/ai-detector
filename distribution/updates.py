"""The desktop app's signed update feeds, made with each release on Windows and macOS.

Velopack's feed of the new full package joins the packages earlier releases of the same
channel published, gets the build number and channel the app chooses by, and is signed with
the release key (release_signatures.py); DesktopUpdates.kt reads it. Macs that run 1.0 update
with Sparkle: their feed gets one item, the disk image of this app, which then updates itself.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"
# Velopack's name for each system, in the name of its feed.
CHANNELS = {"windows-x64": "win", "macos-arm64": "osx"}


def numeric_version(value: str) -> tuple[int, ...]:
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", value):
        raise ValueError("Version must be numeric X.Y.Z, for example 1.2.3")
    return tuple(map(int, value.split(".")))


def newer_than(version: str, previous: list[str]) -> None:
    current = numeric_version(version)
    if any(current <= numeric_version(old) for old in previous):
        raise ValueError("An update must be newer than every version in its channel")


def feed_name(platform: str) -> str:
    return f"releases.{CHANNELS[platform]}.json"


def fetch_feed(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        # The first release has no feed. Network/server errors must fail the build.
        if error.code != 404:
            raise
        error.close()
        return None


def prepare(
    output: Path, platform: str, version: str, feed_url: str, public_key: str
) -> None:
    """The channel's published feed, kept for publish: this version must be newer."""
    from release_signatures import verify_feed

    envelope = fetch_feed(feed_url.rstrip("/") + "/" + feed_name(platform))
    if envelope is None:
        return
    feed = verify_feed(envelope, public_key, platform)
    newer_than(version, [asset["Version"] for asset in json.loads(feed)["Assets"]])
    (output / f"previous-{platform}-feed.json").write_bytes(feed)


def publish(
    output: Path,
    platform: str,
    version: str,
    build_version: str,
    release_url: str,
    private_key: str,
    public_key: str,
    channel: str = "stable",
) -> None:
    """The channel's signed feed with this release's full package, in output/."""
    from release_signatures import sign_feed

    name = feed_name(platform)
    generated = json.loads((output / "velopack" / name).read_text())
    previous = output / f"previous-{platform}-feed.json"
    assets = json.loads(previous.read_text())["Assets"] if previous.exists() else []
    newer_than(version, [asset["Version"] for asset in assets])
    newer_than(build_version, [asset["BuildVersion"] for asset in assets])
    current = [
        asset
        for asset in generated["Assets"]
        if asset["Version"] == version and asset["Type"] == "Full"
    ]
    if not current:
        raise ValueError("Velopack did not produce a full package for this version")
    for asset in current:
        file = asset["FileName"]
        shutil.copy2(output / "velopack" / file, output / file)
        # The packages stay on the release that made them; the feed moves on.
        asset["FileName"] = release_url.rstrip("/") + "/" + urllib.parse.quote(file)
        asset["BuildVersion"] = build_version
        asset["ReleaseChannel"] = channel
    assets += current
    versions = sorted(
        {asset["Version"] for asset in assets}, key=numeric_version, reverse=True
    )[:3]
    feed = {"Assets": [asset for asset in assets if asset["Version"] in versions]}
    for asset in feed["Assets"]:
        if (
            asset["PackageId"] != "AIDetector"
            or not re.fullmatch(r"[a-fA-F0-9]{64}", asset["SHA256"])
            or asset["Size"] <= 0
        ):
            raise ValueError(
                "Every signed package must have its identity, size and SHA256"
            )
    (output / name).write_bytes(
        sign_feed(json.dumps(feed).encode(), private_key, public_key, platform)
    )


def sparkle_signature(sdk: Path, feed: Path, *, verify: bool = False) -> None:
    subprocess.run(
        [
            str(sdk / "bin/sign_update"),
            "--ed-key-file",
            "-",
            *(["--verify"] if verify else []),
            str(feed),
        ],
        input=os.environ["SPARKLE_PRIVATE_KEY"],
        text=True,
        check=True,
    )


def sparkle_items(feed: bytes) -> list[tuple[str, ET.Element]]:
    result = []
    for item in ET.fromstring(feed).findall("./channel/item"):
        enclosure = item.find("enclosure")
        version = item.findtext(f"{{{SPARKLE}}}version")
        if enclosure is not None:
            result.append((version, enclosure))
    return sorted(result, key=lambda item: numeric_version(item[0]), reverse=True)


def publish_bridge(
    output: Path, version: str, build_version: str, release_url: str, sdk: Path
) -> None:
    """For Macs that run 1.0: a Sparkle feed with this release's disk image, in output/."""
    folder = output / "sparkle"
    folder.mkdir()
    shutil.copy2(output / f"AI-Detector-{version}-macos-arm64.dmg", folder)
    subprocess.run(
        [
            str(sdk / "bin/generate_appcast"),
            "--ed-key-file",
            "-",
            "--maximum-versions",
            "1",
            "--maximum-deltas",
            "0",
            "--download-url-prefix",
            release_url.rstrip("/") + "/",
            str(folder),
        ],
        input=os.environ["SPARKLE_PRIVATE_KEY"],
        text=True,
        check=True,
    )
    feed = folder / "appcast.xml"
    items = sparkle_items(feed.read_bytes())
    if (
        len(items) != 1
        or items[0][0] != build_version
        or not items[0][1].get(f"{{{SPARKLE}}}edSignature")
    ):
        raise ValueError(
            "Sparkle did not produce a signed item for this build; check the key pair and the app's CFBundleVersion"
        )
    sparkle_signature(sdk, feed)
    shutil.copy2(feed, output / "appcast.xml")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "publish"])
    parser.add_argument(
        "--platform", choices=["macos-arm64", "windows-x64"], required=True
    )
    parser.add_argument("--output", type=Path, default=Path("application-dist"))
    parser.add_argument("--version", required=True)
    parser.add_argument("--build-version", required=True)
    parser.add_argument("--channel", choices=["stable", "preview"], default="stable")
    parser.add_argument("--feed-url")
    parser.add_argument("--release-url")
    parser.add_argument("--sparkle", type=Path, help="Sparkle's tools, for 1.0's Macs")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.output,
            args.platform,
            args.version,
            args.feed_url,
            os.environ["SPARKLE_PUBLIC_KEY"],
        )
    else:
        publish(
            args.output,
            args.platform,
            args.version,
            args.build_version,
            args.release_url,
            os.environ["SPARKLE_PRIVATE_KEY"],
            os.environ["SPARKLE_PUBLIC_KEY"],
            args.channel,
        )
        if args.platform == "macos-arm64":
            publish_bridge(
                args.output,
                args.version,
                args.build_version,
                args.release_url,
                args.sparkle,
            )
