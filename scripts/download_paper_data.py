from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Any


NEMAR_MANIFEST = "https://data.nemar.org/nm000111/v1.0.1/manifest.json"
HMC_ROOT = "https://physionet.org/files/hmc-sleep-staging/1.1"
USER_AGENT = "BrainAgent-Reproduction/1.0"


def _request(url: str):
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def _file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_blob_hash(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checksum(path: Path, algorithm: str) -> str:
    normalized = algorithm.lower().replace("-", "")
    if normalized == "git":
        return _git_blob_hash(path)
    if normalized in {"sha1", "sha256", "sha512", "md5"}:
        return _file_hash(path, normalized)
    raise ValueError(f"Unsupported checksum algorithm: {algorithm}")


def _download(
    url: str,
    destination: Path,
    expected_checksum: str | None = None,
    checksum_algorithm: str = "sha256",
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (
        expected_checksum is None
        or _checksum(destination, checksum_algorithm) == expected_checksum
    ):
        print(f"ready {destination}", flush=True)
        return
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"download {destination}", flush=True)
    curl = shutil.which("curl")
    resumed = bool(curl and temporary.exists() and temporary.stat().st_size > 0)

    def transfer(resume: bool) -> None:
        if not curl:
            with urllib.request.urlopen(
                _request(url), timeout=120
            ) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output, length=8 * 1024 * 1024)
            return
        command = [
            curl,
            "--location",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "8",
            "--retry-all-errors",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "20",
            "--speed-time",
            "30",
            "--speed-limit",
            "1024",
        ]
        if resume:
            command.extend(["--continue-at", "-"])
        command.extend(
            [
                "--user-agent",
                USER_AGENT,
                "--output",
                str(temporary),
                url,
            ]
        )
        subprocess.run(
            command,
            check=True,
        )

    transfer(resumed)
    mismatch = (
        expected_checksum
        and _checksum(temporary, checksum_algorithm) != expected_checksum
    )
    if mismatch and resumed:
        print(f"resume checksum failed; retrying from byte zero: {destination}", flush=True)
        temporary.unlink(missing_ok=True)
        transfer(False)
    if (
        expected_checksum
        and _checksum(temporary, checksum_algorithm) != expected_checksum
    ):
        actual = _checksum(temporary, checksum_algorithm)
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"{checksum_algorithm} mismatch for {destination}: "
            f"expected {expected_checksum}, got {actual}"
        )
    temporary.replace(destination)


def _nemar_items() -> list[dict[str, Any]]:
    with urllib.request.urlopen(_request(NEMAR_MANIFEST), timeout=120) as response:
        return json.load(response)


def download_isruc(root: Path, metadata_only: bool = False) -> None:
    prefixes = tuple(f"sub-I{index:03d}/" for index in range(1, 7))
    suffixes = (
        "_eeg.edf",
        "_eeg.json",
        "_channels.tsv",
        "_events.tsv",
        "_events.json",
        "_scans.tsv",
    )
    selected = [
        item
        for item in _nemar_items()
        if item["path"].startswith(prefixes) and item["path"].endswith(suffixes)
    ]
    if metadata_only:
        selected = [item for item in selected if int(item["size"]) < 1_000_000]
    for item in sorted(selected, key=lambda value: int(value["size"])):
        destination = root / "isruc" / item["path"]
        _download(
            item.get("bytes_url") or item["url"],
            destination,
            item["checksum"],
            item.get("checksum_algorithm", "sha256"),
        )


def _hmc_checksums() -> dict[str, str]:
    with urllib.request.urlopen(_request(f"{HMC_ROOT}/SHA256SUMS.txt"), timeout=120) as response:
        text = response.read().decode("utf-8")
    checksums = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        checksum, relative = line.split(maxsplit=1)
        checksums[relative.lstrip("*")] = checksum
    return checksums


def download_hmc(root: Path) -> None:
    checksums = _hmc_checksums()
    for index in range(1, 5):
        subject = f"SN{index:03d}"
        for filename in (
            f"{subject}.edf",
            f"{subject}_sleepscoring.edf",
            f"{subject}_sleepscoring.txt",
        ):
            relative = f"recordings/{filename}"
            _download(
                f"{HMC_ROOT}/{relative}",
                root / "hmc" / filename,
                checksums.get(relative),
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the 6 ISRUC + 4 HMC paper subset")
    parser.add_argument("--root", required=True, help="Destination data root")
    parser.add_argument("--dataset", choices=["all", "isruc", "hmc"], default="all")
    parser.add_argument("--metadata-only", action="store_true", help="Download only ISRUC sidecars")
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if args.dataset in {"all", "isruc"}:
        download_isruc(root, metadata_only=args.metadata_only)
    if args.dataset in {"all", "hmc"}:
        download_hmc(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
