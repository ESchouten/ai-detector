"""What a tag or a branch is released as, for every job of a release."""

import os
import re
from pathlib import Path
from urllib.parse import quote

NUMBER = r"(?:0|[1-9]\d*)"
RELEASE = re.compile(
    rf"v(?P<version>{NUMBER}\.{NUMBER}\.{NUMBER})(?P<candidate>-[0-9A-Za-z.-]+)?"
)


def release_config(ref: str, repository: str, run_number: int) -> dict[str, str]:
    tag = ref.removeprefix("refs/tags/")
    release = RELEASE.fullmatch(tag)
    if ref.startswith("refs/heads/"):
        # The Android app finds its own next version by this tag (Versions.kt).
        tag = f"test-0.0.{run_number}"
    elif not release and not tag.startswith("test-"):
        raise ValueError("Use a tag like v1.2.3, v1.2.3-rc.0 or test-*, or a branch")
    official = release and not release["candidate"]
    version = release["version"] if official else f"0.0.{run_number}"
    # A candidate has the number of a preview, and a name of its own.
    name = tag.removeprefix("v") if release else version
    downloads = f"https://github.com/{repository}/releases/download"
    return {
        "version": version,
        # What people read.
        "name": name,
        # What the programs say they are. No other build says the same.
        "reference": tag if official else name,
        # One numbering for releases and previews, by which apps know what is newer.
        "build_version": f"{run_number}.0.0",
        "channel": "stable" if official else "preview",
        "tag": tag,
        "release_url": f"{downloads}/{quote(tag, safe='')}",
        # Installed apps read what is new here, those of versions 1.0 and 2.0 too.
        "feed_url": f"{downloads}/app-update-channels",
    }


if __name__ == "__main__":
    config = release_config(
        os.environ["GITHUB_REF"],
        os.environ["GITHUB_REPOSITORY"],
        int(os.environ["GITHUB_RUN_NUMBER"]),
    )
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.writelines(f"{key}={value}\n" for key, value in config.items())
