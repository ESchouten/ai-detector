"""This computer's networks, and the devices it has spoken to on them."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import subprocess
import sys
from pathlib import Path

import ifaddr

CONNECTIONS_AT_ONCE = 256


def local_addresses() -> list[tuple[str, str]]:
    """(connection, address) of each IPv4 address that is not loopback."""
    found = []
    for adapter in ifaddr.get_adapters():
        for ip in adapter.ips:
            if isinstance(ip.ip, str) and not ipaddress.ip_address(ip.ip).is_loopback:
                found.append((adapter.nice_name, ip.ip))
    return found


def lan_addresses() -> list[str]:
    """Where other devices reach this computer; not link-local addresses,
    which a computer gives itself when no network gave it one."""
    return [
        address
        for _, address in local_addresses()
        if not address.startswith("169.254.")
    ]


def neighbours(address: str) -> list[str]:
    """The other addresses of a home or farm network this computer is on."""
    ip = ipaddress.ip_address(address)
    if not ip.is_private or ip.is_link_local or ip.is_loopback:
        return []
    network = address.rsplit(".", 1)[0]
    return [
        host for host in (f"{network}.{n}" for n in range(1, 255)) if host != address
    ]


def nearby(host: str) -> bool:
    return any(host in neighbours(address) for _, address in local_addresses())


_limit = asyncio.Semaphore(CONNECTIONS_AT_ONCE)


async def is_open(host: str, port: int, within: float = 0.5) -> bool:
    async with _limit:
        try:
            _, writer = await asyncio.wait_for(
                asyncio.open_connection(host, port), within
            )
        except (OSError, TimeoutError):
            return False
        writer.close()
        return True


def mac_address(value: str | None) -> str | None:
    """aa:bb:cc:dd:ee:ff; macOS leaves out leading zeros, Windows writes dashes."""
    parts = (value or "").strip().lower().replace("-", ":").split(":")
    if len(parts) != 6 or not all(
        re.fullmatch(r"[0-9a-f]{1,2}", part) for part in parts
    ):
        return None
    mac = ":".join(part.zfill(2) for part in parts)
    # Asked for and never heard back from, or broadcast.
    return None if mac in ("00:00:00:00:00:00", "ff:ff:ff:ff:ff:ff") else mac


def neighbour_table(text: str) -> dict[str, str]:
    """Address -> MAC address, from the ARP table as Linux, macOS and Windows write it."""
    table = {}
    for line in text.splitlines():
        address = re.search(r"(?:^|[\s(])(\d{1,3}(?:\.\d{1,3}){3})(?=[\s)])", line)
        mac = re.search(
            r"(?:^|\s)([0-9a-f]{1,2}(?:[:-][0-9a-f]{1,2}){5})(?=\s|$)", line, re.I
        )
        found = mac_address(mac[1]) if mac else None
        if address and found:
            table[address[1]] = found
    return table


async def read_neighbours() -> dict[str, str]:
    try:
        if sys.platform == "linux":
            return neighbour_table(Path("/proc/net/arp").read_text())
        process = await asyncio.create_subprocess_exec(
            "arp",
            "-a" if sys.platform == "win32" else "-an",
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output, _ = await asyncio.wait_for(process.communicate(), 5)
        return neighbour_table(output.decode(errors="replace"))
    except (OSError, TimeoutError):
        return {}
