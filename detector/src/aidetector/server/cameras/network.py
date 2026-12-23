"""This computer's networks, and the devices on them."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
from collections.abc import Collection
from ipaddress import IPv4Address, ip_address
from pathlib import Path

import ifaddr

ANSWERS_WITHIN = 0.5
_at_once = asyncio.Semaphore(256)
_ARP_ADDRESS = re.compile(r"(?<![\d.])\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")
_ARP_MAC = re.compile(r"(?<![0-9a-f:-])[0-9a-f]{1,2}(?:[:-][0-9a-f]{1,2}){5}", re.I)
_NOBODY = {"00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff"}
"""Asked for and never heard of, or everyone."""


def own_addresses() -> list[str]:
    """The addresses this computer has on its networks."""
    return [
        ip.ip
        for adapter in ifaddr.get_adapters()
        for ip in adapter.ips
        if isinstance(ip.ip, str) and not ip_address(ip.ip).is_loopback
    ]


def reachable_addresses() -> list[str]:
    """Where other devices reach this computer. A link-local address is one it
    gave itself when no network gave it any."""
    return [a for a in own_addresses() if not ip_address(a).is_link_local]


def neighbours(address: str) -> list[str]:
    """The other addresses of the home or farm network of this one."""
    own = IPv4Address(address)
    if not own.is_private or own.is_link_local or own.is_loopback:
        return []
    first = int(own) & ~0xFF
    return [str(a) for n in range(1, 255) if (a := IPv4Address(first + n)) != own]


def everyone() -> list[str]:
    """Every address on this computer's networks, once and without its own."""
    own = own_addresses()
    others = dict.fromkeys(other for address in own for other in neighbours(address))
    return [address for address in others if address not in own]


async def is_open(host: str, port: int) -> bool:
    """Whether something answers there. Asking also makes the computer look up
    the device's MAC address."""
    async with _at_once:
        try:
            async with asyncio.timeout(ANSWERS_WITHIN):
                _, writer = await asyncio.open_connection(host, port)
        except OSError:
            return False
        writer.close()
        return True


async def answering(hosts: Collection[str], ports: Collection[int]) -> set[str]:
    """The hosts where one of these ports is open."""
    asked = [(host, port) for host in hosts for port in ports]
    answers = await asyncio.gather(*(is_open(*each) for each in asked))
    return {host for (host, _), answer in zip(asked, answers, strict=True) if answer}


def mac_address(text: str | None) -> str | None:
    """As aa:bb:cc:dd:ee:ff: Windows writes dashes, and macOS leaves out zeros."""
    if not text or not _ARP_MAC.fullmatch(text.strip()):
        return None
    parts = text.strip().lower().replace("-", ":").split(":")
    mac = ":".join(part.zfill(2) for part in parts)
    return None if mac in _NOBODY else mac


def mac_addresses(table: str) -> dict[str, str]:
    """By IP address, from the table of Linux, macOS or Windows."""
    found = {}
    for line in table.splitlines():
        address, mac = _ARP_ADDRESS.search(line), _ARP_MAC.search(line)
        if address and mac and (known := mac_address(mac[0])):
            found[address[0]] = known
    return found


async def devices() -> dict[str, str]:
    """The MAC address of each device this computer spoke to lately, by IP address."""
    try:
        if sys.platform == "linux":
            return mac_addresses(Path("/proc/net/arp").read_text())
        process = await asyncio.create_subprocess_exec(
            "arp",
            "-a" if sys.platform == "win32" else "-an",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=0x08000000 if sys.platform == "win32" else 0,
        )
        table, _ = await asyncio.wait_for(process.communicate(), 5)
        return mac_addresses(table.decode("utf-8", "replace"))
    except OSError:
        return {}
