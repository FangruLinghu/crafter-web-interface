## data/download.py
"""Explicit dataset download and extraction utilities.

The module supports the CIFAR-10 archive and the ImageNet/ILSVRC release
artifacts used by the reproduction pipeline.  ImageNet archives are not
silently substituted when their source is unavailable: callers must provide
either a local archive or an explicit source URL.

Command-line examples
---------------------

Download and extract CIFAR-10::

    python data/download.py --dataset cifar10

Download an ImageNet release from a local archive::

    python data/download.py --dataset ilsvrc2010 \
        --archive /datasets/ILSVRC2010_img_train.tar

Download an ImageNet release from an explicit URL::

    python data/download.py --dataset ilsvrc2012 \
        --url https://example.org/authorized/ILSVRC2012_img_train.tar

The corresponding ImageNet environment variables may be used instead of
``--url``:

``REPRO_ILSVRC2010_URL``
``REPRO_ILSVRC2010_TEST_URL``
``REPRO_ILSVRC2012_URL``
``REPRO_ILSVRC2012_TEST_URL``
``REPRO_FALL2011_URL``
``REPRO_FALL2009_URL``

No credential is written to disk or printed.  If a source needs credentials,
the caller may use an authorized URL or a pre-authenticated local file.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

from utils.paths import dataset_root, get_project_paths

__all__ = [
    "ARCHIVE_ENVIRONMENT_VARIABLES",
    "CIFAR10_ARCHIVE_NAME",
    "CIFAR10_URL",
    "DatasetDownloadError",
    "DatasetSpec",
    "DATASET_SPECS",
    "download_archive",
    "download_cifar10",
    "download_dataset",
    "extract_archive",
    "main",
    "verify_checksum",
]

CIFAR10_ARCHIVE_NAME = "cifar-10-python.tar.gz"
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

# Environment variables contain explicit, authorized source locations.  They
# are intentionally dataset-specific so an unavailable release cannot be
# silently replaced by another dataset or archive.
ARCHIVE_ENVIRONMENT_VARIABLES: Mapping[str, str] = {
    "cifar10": "REPRO_CIFAR10_URL",
    "ilsvrc2010": "REPRO_ILSVRC2010_URL",
    "ilsvrc2010_test": "REPRO_ILSVRC2010_TEST_URL",
    "ilsvrc2012": "REPRO_ILSVRC2012_URL",
    "ilsvrc2012_test": "REPRO_ILSVRC2012_TEST_URL",
    "fall2011": "REPRO_FALL2011_URL",
    "fall2009": "REPRO_FALL2009_URL",
}

_CHUNK_SIZE = 1024 * 1024
_DOWNLOAD_TIMEOUT_SECONDS = 60
_USER_AGENT = "AlexNet-reproduction-data-downloader/1.0"


class DatasetDownloadError(RuntimeError):
    """Raised when a required dataset artifact cannot be obtained."""


@dataclass(frozen=True)
class DatasetSpec:
    """Description of one downloadable dataset release artifact.

    Attributes:
        name: Canonical dataset identifier.
        archive_name: Preferred archive filename.
        default_url: Public source URL, if a stable public source exists.
        url_environment_variable: Environment variable containing an explicit
            authorized source URL for restricted releases.
        required: Whether the artifact is required for the dataset to be
            considered prepared.
        extraction_root: Directory relative to the raw dataset root into which
            the archive is extracted.
    """

    name: str
    archive_name: str
    default_url: Optional[str]
    url_environment_variable: str
    required: bool
    extraction_root: str

    def source_url(self) -> Optional[str]:
        """Return the configured source URL for this release artifact.

        Returns:
            The environment override when present, otherwise the public
            default URL.  ``None`` means that no source was configured.
        """
        environment_value = os.environ.get(self.url_environment_variable)
        if environment_value:
            return environment_value
        return self.default_url


DATASET_SPECS: Mapping[str, DatasetSpec] = {
    "cifar10": DatasetSpec(
        name="cifar10",
        archive_name=CIFAR10_ARCHIVE_NAME,
        default_url=CIFAR10_URL,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES["cifar10"],
        required=True,
        extraction_root="",
    ),
    "ilsvrc2010": DatasetSpec(
        name="ilsvrc2010",
        archive_name="ILSVRC2010_img_train.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES["ilsvrc2010"],
        required=True,
        extraction_root="train",
    ),
    "ilsvrc2010_test": DatasetSpec(
        name="ilsvrc2010_test",
        archive_name="ILSVRC2010_img_test.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES[
            "ilsvrc2010_test"
        ],
        required=True,
        extraction_root="test",
    ),
    "ilsvrc2012": DatasetSpec(
        name="ilsvrc2012",
        archive_name="ILSVRC2012_img_train.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES["ilsvrc2012"],
        required=True,
        extraction_root="train",
    ),
    "ilsvrc2012_test": DatasetSpec(
        name="ilsvrc2012_test",
        archive_name="ILSVRC2012_img_test.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES[
            "ilsvrc2012_test"
        ],
        required=True,
        extraction_root="test",
    ),
    "fall2011": DatasetSpec(
        name="fall2011",
        archive_name="imagenet_fall2011.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES["fall2011"],
        required=True,
        extraction_root="fall2011",
    ),
    "fall2009": DatasetSpec(
        name="fall2009",
        archive_name="imagenet_fall2009.tar",
        default_url=None,
        url_environment_variable=ARCHIVE_ENVIRONMENT_VARIABLES["fall2009"],
        required=True,
        extraction_root="fall2009",
    ),
}

_DATASET_GROUPS: Mapping[str, Sequence[str]] = {
    "all": tuple(DATASET_SPECS),
    "cifar10": ("cifar10",),
    "ilsvrc2010": ("ilsvrc2010", "ilsvrc2010_test"),
    "ilsvrc2012": ("ilsvrc2012", "ilsvrc2012_test"),
    "fall2011": ("fall2011",),
    "fall2009": ("fall2009",),
}


def _safe_archive_member_path(archive_root: Path, member_name: str) -> Path:
    """Return a path guaranteed to remain beneath ``archive_root``.

    Args:
        archive_root: Root directory for extraction.
        member_name: Path recorded in an archive.

    Returns:
        The resolved destination path.

    Raises:
        DatasetDownloadError: If the member escapes the extraction root.
    """
    destination = (archive_root / member_name).resolve()
    try:
        destination.relative_to(archive_root.resolve())
    except ValueError as error:
        raise DatasetDownloadError(
            f"Archive member escapes the extraction directory: {member_name!r}"
        ) from error
    return destination


def _is_within(directory: Path, target: Path) -> bool:
    """Return whether ``target`` is inside ``directory``."""
    try:
        target.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def extract_archive(
    archive_path: Path,
    destination: Path,
    *,
    strip_components: int = 0,
) -> Path:
    """Safely extract a tar or zip archive.

    The extraction rejects absolute paths, parent-directory traversal, and
    symbolic links that point outside the destination directory.

    Args:
        archive_path: Existing archive to extract.
        destination: Directory receiving extracted files.
        strip_components: Number of leading path components to remove from each
            archive member.

    Returns:
        The destination directory.

    Raises:
        DatasetDownloadError: If the archive is missing, unsupported, corrupt,
            or contains an unsafe member.
    """
    archive_path = Path(archive_path).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()

    if not archive_path.is_file():
        raise DatasetDownloadError(f"Archive does not exist: {archive_path}")
    destination.mkdir(parents=True, exist_ok=True)

    try:
        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, mode="r:*") as archive:
                members = archive.getmembers()
                for member in members:
                    _validate_tar_member(destination, member, strip_components)
                archive.extractall(destination, members=members, filter="data")
        elif zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    _validate_zip_member(destination, member, strip_components)
                archive.extractall(destination)
        else:
            raise DatasetDownloadError(
                f"Unsupported or corrupt archive format: {archive_path}"
            )
    except (tarfile.TarError, zipfile.BadZipFile, OSError) as error:
        raise DatasetDownloadError(
            f"Failed to extract archive {archive_path}: {error}"
        ) from error

    return destination


def _stripped_member_parts(name: str, strip_components: int) -> tuple[str, ...]:
    """Return safe member components after removing leading components."""
    normalized = name.replace("\\", "/")
    parts = tuple(part for part in normalized.split("/") if part not in ("", "."))
    if strip_components:
        parts = parts[strip_components:]
    if not parts:
        raise DatasetDownloadError("Archive contains an empty member path")
    if any(part == ".." for part in parts):
        raise DatasetDownloadError(
            f"Archive contains a parent-directory traversal: {name!r}"
        )
    return parts


def _validate_tar_member(
    destination: Path,
    member: tarfile.TarInfo,
    strip_components: int,
) -> None:
    """Validate one tar member before extraction."""
    parts = _stripped_member_parts(member.name, strip_components)
    target = destination.joinpath(*parts)

    if member.issym() or member.islnk():
        link_target = Path(member.linkname)
        if member.islnk():
            resolved_link = target
        else:
            resolved_link = (target.parent / link_target).resolve()
        if not _is_within(destination, resolved_link):
            raise DatasetDownloadError(
                f"Archive contains an unsafe link: {member.name!r}"
            )
        return

    if not (member.isfile() or member.isdir()):
        raise DatasetDownloadError(
            f"Archive contains an unsupported member type: {member.name!r}"
        )

    if not _is_within(destination, target):
        raise DatasetDownloadError(
            f"Archive member escapes the extraction directory: {member.name!r}"
        )


def _validate_zip_member(
    destination: Path,
    member: zipfile.ZipInfo,
    strip_components: int,
) -> None:
    """Validate one zip member before extraction."""
    parts = _stripped_member_parts(member.filename, strip_components)
    target = destination.joinpath(*parts)
    if not _is_within(destination, target):
        raise DatasetDownloadError(
            f"Archive member escapes the extraction directory: {member.filename!r}"
        )


def verify_checksum(
    path: Path,
    expected_sha256: str,
    *,
    chunk_size: int = _CHUNK_SIZE,
) -> bool:
    """Compute and compare a file's SHA-256 digest.

    Args:
        path: File to hash.
        expected_sha256: Expected lowercase hexadecimal digest.
        chunk_size: Number of bytes read at a time.

    Returns:
        ``True`` when the digest matches and ``False`` otherwise.

    Raises:
        DatasetDownloadError: If the file does not exist.
    """
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise DatasetDownloadError(f"Cannot checksum missing file: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as source:
        while True:
            chunk = source.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower() == expected_sha256.lower()


def download_archive(
    url: str,
    destination: Path,
    *,
    overwrite: bool = False,
    timeout: int = _DOWNLOAD_TIMEOUT_SECONDS,
) -> Path:
    """Download one URL to a local file atomically.

    Args:
        url: Source URL.
        destination: Destination archive path.
        overwrite: Whether an existing destination should be replaced.
        timeout: Network timeout in seconds.

    Returns:
        The destination path.

    Raises:
        DatasetDownloadError: If the URL is invalid or the download fails.
    """
    source_url = str(url).strip()
    if not source_url:
        raise DatasetDownloadError("Download URL must not be empty")

    archive_path = Path(destination).expanduser().resolve()
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists() and not overwrite:
        return archive_path

    temporary_path = archive_path.with_name(f".{archive_path.name}.partial")
    request = urllib.request.Request(
        source_url,
        headers={"User-Agent": _USER_AGENT},
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with temporary_path.open("wb") as destination_file:
                shutil.copyfileobj(response, destination_file, length=_CHUNK_SIZE)
        temporary_path.replace(archive_path)
    except (OSError, urllib.error.URLError, urllib.error.HTTPError) as error:
        temporary_path.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"Failed to download dataset archive from {source_url}: {error}"
        ) from error

    return archive_path


def download_cifar10(
    output_dir: Optional[Path] = None,
    *,
    url: Optional[str] = None,
    archive_path: Optional[Path] = None,
    overwrite: bool = False,
    extract: bool = True,
) -> Path:
    """Download and optionally extract the standard CIFAR-10 archive.

    Args:
        output_dir: Raw CIFAR-10 directory.  Defaults to the canonical dataset
            root.
        url: Explicit source URL.  Defaults to the standard Toronto URL or the
            ``REPRO_CIFAR10_URL`` environment variable.
        archive_path: Explicit local archive path.  If provided, no network
            request is made.
        overwrite: Whether an existing archive should be redownloaded.
        extract: Whether the archive should be extracted.

    Returns:
        Path to the downloaded archive.
    """
    raw_root = Path(output_dir) if output_dir is not None else dataset_root("cifar10")
    raw_root = raw_root.expanduser().resolve()
    raw_root.mkdir(parents=True, exist_ok=True)

    archive = (
        Path(archive_path).expanduser().resolve()
        if archive_path is not None
        else raw_root / CIFAR10_ARCHIVE_NAME
    )
    if archive_path is None:
        source_url = url or DATASET_SPECS["cifar10"].source_url()
        if source_url is None:
            raise DatasetDownloadError(
                "No CIFAR-10 source is configured."
            )
        download_archive(source_url, archive, overwrite=overwrite)

    if extract:
        extract_archive(archive, raw_root)
    return archive


def _dataset_archive_location(spec: DatasetSpec, root: Path) -> Path:
    """Return the canonical archive location for a dataset specification."""
    if spec.extraction_root:
        return root / spec.extraction_root / spec.archive_name
    return root / spec.archive_name


def _dataset_extraction_location(spec: DatasetSpec, root: Path) -> Path:
    """Return the canonical extraction location for a dataset specification."""
    if spec.extraction_root:
        return root / spec.extraction_root
    return root


def download_dataset(
    dataset: str,
    *,
    output_dir: Optional[Path] = None,
    url: Optional[str] = None,
    archive_path: Optional[Path] = None,
    overwrite: bool = False,
    extract: bool = True,
    expected_sha256: Optional[str] = None,
) -> Path:
    """Download and extract one configured dataset artifact.

    Args:
        dataset: Canonical dataset identifier from :data:`DATASET_SPECS`.
        output_dir: Raw dataset directory.  Defaults to the canonical path.
        url: Explicit source URL for restricted releases.
        archive_path: Existing local archive to use instead of downloading.
        overwrite: Whether an existing archive should be replaced.
        extract: Whether the archive should be extracted.
        expected_sha256: Optional expected SHA-256 digest.

    Returns:
        Path to the local archive.

    Raises:
        DatasetDownloadError: If the dataset is unknown, no source is
            configured, or the checksum does not match.
    """
    normalized = dataset.strip().lower().replace("-", "_")
    if normalized not in DATASET_SPECS:
        supported = ", ".join(sorted(DATASET_SPECS))
        raise DatasetDownloadError(
            f"Unsupported dataset {dataset!r}; supported datasets: {supported}"
        )

    spec = DATASET_SPECS[normalized]
    root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else dataset_root(spec.name)
    )
    root.mkdir(parents=True, exist_ok=True)
    archive = (
        Path(archive_path).expanduser().resolve()
        if archive_path is not None
        else _dataset_archive_location(spec, root)
    )

    if archive_path is None:
        source_url = url or spec.source_url()
        if source_url is None:
            variable = spec.url_environment_variable
            raise DatasetDownloadError(
                f"No source is configured for {spec.name}. Provide --archive or "
                f"--url, or set {variable} to an authorized source URL."
            )
        download_archive(source_url, archive, overwrite=overwrite)
    elif not archive.is_file():
        raise DatasetDownloadError(f"Archive does not exist: {archive}")

    if expected_sha256 is not None and not verify_checksum(
        archive, expected_sha256
    ):
        archive.unlink(missing_ok=True)
        raise DatasetDownloadError(
            f"SHA-256 checksum mismatch for downloaded archive: {archive}"
        )

    if extract:
        extract_archive(archive, _dataset_extraction_location(spec, root))
    return archive


def _selected_specs(dataset: str) -> Iterable[DatasetSpec]:
    """Return specifications selected by a dataset group or identifier."""
    normalized = dataset.strip().lower().replace("-", "_")
    if normalized in _DATASET_GROUPS:
        names = _DATASET_GROUPS[normalized]
    elif normalized in DATASET_SPECS:
        names = (normalized,)
    else:
        supported = ", ".join(sorted(set(_DATASET_GROUPS) | set(DATASET_SPECS)))
        raise DatasetDownloadError(
            f"Unsupported dataset {dataset!r}; supported values: {supported}"
        )
    return (DATASET_SPECS[name] for name in names)


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser for dataset preparation.

    Returns:
        The configured argument parser.
    """
    parser = argparse.ArgumentParser(
        description="Download and extract datasets used by the reproduction.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        help=(
            "Dataset or dataset group to prepare. Supported values: "
            "all, cifar10, ilsvrc2010, ilsvrc2012, fall2011, fall2009, or "
            "an individual release identifier."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Raw dataset directory. Defaults to the canonical dataset path.",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Explicit authorized source URL for the selected release.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="Existing local archive to extract instead of downloading.",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 digest of the archive.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing local archive by downloading it again.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download the archive without extracting it.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the dataset preparation command-line interface.

    Args:
        argv: Optional argument vector excluding the program name.

    Returns:
        Process exit status.  Zero indicates success.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        for spec in _selected_specs(args.dataset):
            output_dir = args.output_dir
            if output_dir is None:
                output_dir = dataset_root(spec.name)
            elif len(tuple(_selected_specs(args.dataset))) > 1:
                output_dir = Path(output_dir) / spec.name

            archive = download_dataset(
                spec.name,
                output_dir=output_dir,
                url=args.url,
                archive_path=args.archive,
                overwrite=args.overwrite,
                extract=not args.no_extract,
                expected_sha256=args.sha256,
            )
            print(f"Prepared {spec.name}: {archive}")
    except (DatasetDownloadError, OSError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())