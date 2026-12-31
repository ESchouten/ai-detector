"""Add a release to the signed lists by which installed apps on Windows and the Mac find it.

A list offers the newest release and the newest preview. Each new one takes the place of the one
before it in the list that is published, which is then signed again with the release key. The app
reads Velopack's list (Feed.kt), and so do versions 1.0 and 2.0 on Windows. On the Mac those read
Sparkle's, which offers them the disk image of this app.
"""

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from release_signatures import sign_feed, verify_feed

# Velopack's name for each system.
SYSTEMS = {"windows-x64": "win", "macos-arm64": "osx"}
SPARKLE = "http://www.andymatuschak.org/xml-namespaces/sparkle"


def published(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        # Before the first release there is no list. Any other answer has to stop this one.
        with error:
            if error.code != 404:
                raise
        return None


def must_be_newer(build: str, others: list[str]) -> None:
    def number(version: str) -> list[int]:
        return [int(part) for part in version.split(".")]

    if any(number(build) <= number(other) for other in others):
        raise ValueError(f"Build {build} has to be newer than {', '.join(others)}")


def add_to_velopack(args) -> None:
    name = f"releases.{SYSTEMS[args.platform]}.json"
    made = json.loads((args.output / "velopack" / name).read_text())["Assets"]
    (package,) = [asset for asset in made if asset["Type"] == "Full"]
    # The package stays with its release.
    package["FileName"] = f"{args.release_url}/{quote(package['FileName'])}"
    # The two that Velopack does not know, by which an app chooses.
    package["BuildVersion"] = args.build_version
    package["ReleaseChannel"] = args.channel

    public_key = os.environ["SPARKLE_PUBLIC_KEY"]
    others = []
    if before := published(f"{args.feed_url}/{name}"):
        others = json.loads(verify_feed(before, public_key, args.platform))["Assets"]
    must_be_newer(args.build_version, [other["BuildVersion"] for other in others])
    kept = [other for other in others if other["ReleaseChannel"] != args.channel]
    (args.output / "feeds" / name).write_bytes(
        sign_feed(
            json.dumps({"Assets": [package, *kept]}).encode(),
            os.environ["SPARKLE_PRIVATE_KEY"],
            public_key,
            args.platform,
        )
    )


def sparkle(tools: Path, tool: str, *arguments: str | Path) -> None:
    subprocess.run(
        [tools / "bin" / tool, "--ed-key-file", "-", *arguments],
        input=os.environ["SPARKLE_PRIVATE_KEY"],
        text=True,
        check=True,
    )


def add_to_sparkle(args) -> None:
    folder = args.output / "sparkle"
    folder.mkdir()
    (image,) = args.output.glob("*.dmg")
    (folder / image.name).hardlink_to(image)
    sparkle(
        args.sparkle,
        "generate_appcast",
        "--download-url-prefix",
        f"{args.release_url}/",
        folder,
    )
    feed = ET.parse(folder / "appcast.xml")
    channel = feed.find("channel")
    (item,) = channel.findall("item")
    if not item.find("enclosure").get(f"{{{SPARKLE}}}edSignature"):
        raise ValueError("Sparkle did not sign the disk image: the app has another key")
    preview = f"{{{SPARKLE}}}channel"
    if args.channel == "preview":
        ET.SubElement(item, preview).text = "preview"

    if before := published(f"{args.feed_url}/appcast.xml"):
        earlier = folder / "published.xml"
        earlier.write_bytes(before)
        sparkle(args.sparkle, "sign_update", "--verify", earlier)
        others = ET.fromstring(before).findall("./channel/item")
        version = f"{{{SPARKLE}}}version"
        must_be_newer(
            item.findtext(version), [other.findtext(version) for other in others]
        )
        own = item.findtext(preview)
        channel.extend([other for other in others if other.findtext(preview) != own])
    ET.register_namespace("sparkle", SPARKLE)
    signed = args.output / "feeds/appcast.xml"
    feed.write(signed, encoding="utf-8", xml_declaration=True)
    sparkle(args.sparkle, "sign_update", signed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=SYSTEMS, required=True)
    parser.add_argument("--output", type=Path, default=Path("application-dist"))
    parser.add_argument("--build-version", required=True)
    parser.add_argument("--channel", choices=["stable", "preview"], required=True)
    parser.add_argument("--release-url", required=True, help="Where its downloads are")
    parser.add_argument("--feed-url", required=True, help="Where the lists are")
    parser.add_argument("--sparkle", type=Path, help="Sparkle's tools, for the Mac")
    args = parser.parse_args()
    (args.output / "feeds").mkdir()
    add_to_velopack(args)
    if args.platform == "macos-arm64":
        add_to_sparkle(args)
