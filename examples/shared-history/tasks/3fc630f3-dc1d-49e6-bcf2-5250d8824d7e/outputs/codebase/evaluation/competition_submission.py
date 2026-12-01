## evaluation/competition_submission.py
"""Formatting utilities for ILSVRC competition prediction files.

The ImageNet challenge used a ranked list of class identifiers for each test
image.  This module writes the common comma-separated competition format:

``<test-index>,<class-1> <class-2> ... <class-5>``

Predictions are emitted in the supplied metadata order and are never
reordered implicitly.  Class mappings used here have the submission direction
(``class index -> class name/WNID``), which is deliberately distinct from the
dataset direction (``class name/WNID -> class index``).
"""

from __future__ import annotations

import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


class CompetitionSubmissionError(ValueError):
    """Raised when a competition submission cannot be produced safely."""


_INDEX_SUFFIX_PATTERN = re.compile(r"(?:^|[_\-])(\d+)$")


def load_class_mapping(path: str | Path) -> dict[int, str]:
    """Load and validate an index-to-class-name mapping.

    Accepted JSON layouts are:

    * ``{"0": "n01440764", "1": "n01443537"}``;
    * ``{"n01440764": 0, "n01443537": 1}`` (dataset direction, inverted here);
    * ``{"class_index": 0, "class_name": "n01440764"}``;
    * ``{"classes": [...]}`` or ``{"class_names": [...]}``.

    Args:
        path: JSON class-mapping artifact.

    Returns:
        A mapping from contiguous zero-based class indices to class names.

    Raises:
        CompetitionSubmissionError: If the artifact is malformed or contains
            duplicate indices or names.
    """
    mapping_path = Path(path)
    try:
        with mapping_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        raise CompetitionSubmissionError(
            f"Unable to load class mapping from {mapping_path}: {error}"
        ) from error

    if not isinstance(payload, Mapping):
        raise CompetitionSubmissionError(
            f"Class mapping {mapping_path} must contain a JSON object."
        )

    raw_mapping: dict[int, str] = {}
    if "classes" in payload:
        classes = payload["classes"]
        if not isinstance(classes, Sequence) or isinstance(classes, (str, bytes)):
            raise CompetitionSubmissionError(
                f"'classes' in {mapping_path} must be a sequence."
            )
        for index, class_name in enumerate(classes):
            raw_mapping[index] = _validate_class_name(class_name, mapping_path)
    elif "class_names" in payload:
        class_names = payload["class_names"]
        if not isinstance(class_names, Sequence) or isinstance(
            class_names, (str, bytes)
        ):
            raise CompetitionSubmissionError(
                f"'class_names' in {mapping_path} must be a sequence."
            )
        for index, class_name in enumerate(class_names):
            raw_mapping[index] = _validate_class_name(class_name, mapping_path)
    elif "class_index" in payload and "class_name" in payload:
        index = _coerce_class_index(payload["class_index"], mapping_path)
        raw_mapping[index] = _validate_class_name(
            payload["class_name"], mapping_path
        )
    else:
        for raw_key, raw_value in payload.items():
            if isinstance(raw_value, int):
                index = raw_value
                class_name = raw_key
            else:
                try:
                    index = int(raw_key)
                except (TypeError, ValueError) as error:
                    raise CompetitionSubmissionError(
                        f"Invalid class mapping entry {raw_key!r} in "
                        f"{mapping_path}."
                    ) from error
                class_name = raw_value
            if index in raw_mapping:
                raise CompetitionSubmissionError(
                    f"Duplicate class index {index} in {mapping_path}."
                )
            raw_mapping[index] = _validate_class_name(class_name, mapping_path)

    return _validate_submission_mapping(raw_mapping, mapping_path)


def _coerce_class_index(value: Any, source: Path) -> int:
    """Convert a JSON class index to an integer."""
    if isinstance(value, bool):
        raise CompetitionSubmissionError(
            f"Class index in {source} must be an integer, not a boolean."
        )
    try:
        index = int(value)
    except (TypeError, ValueError) as error:
        raise CompetitionSubmissionError(
            f"Invalid class index {value!r} in {source}."
        ) from error
    if str(value).strip() not in {str(index), f"{index}.0"}:
        raise CompetitionSubmissionError(
            f"Class index {value!r} in {source} is not an integer."
        )
    return index


def _validate_class_name(value: Any, source: Path) -> str:
    """Validate and normalize one class name or WNID."""
    if not isinstance(value, str):
        raise CompetitionSubmissionError(
            f"Class names in {source} must be strings; got {type(value).__name__}."
        )
    class_name = value.strip()
    if not class_name:
        raise CompetitionSubmissionError(
            f"Class names in {source} must not be empty."
        )
    if any(character.isspace() for character in class_name):
        raise CompetitionSubmissionError(
            f"Class name {class_name!r} in {source} contains whitespace."
        )
    return class_name


def _validate_submission_mapping(
    class_mapping: Mapping[int, str],
    source: Path | str = "<mapping>",
) -> dict[int, str]:
    """Validate the direction and contiguity of a submission mapping."""
    if not isinstance(class_mapping, Mapping):
        raise CompetitionSubmissionError("class_mapping must be a mapping.")

    validated: dict[int, str] = {}
    for raw_index, raw_name in class_mapping.items():
        if isinstance(raw_index, bool):
            raise CompetitionSubmissionError("Class indices must be integers.")
        try:
            index = int(raw_index)
        except (TypeError, ValueError) as error:
            raise CompetitionSubmissionError(
                f"Invalid class index {raw_index!r}."
            ) from error
        if index != raw_index:
            raise CompetitionSubmissionError(
                f"Class index {raw_index!r} is not an integer."
            )
        validated[index] = _validate_class_name(raw_name, source)

    if not validated:
        raise CompetitionSubmissionError("class_mapping must not be empty.")

    expected_indices = set(range(len(validated)))
    actual_indices = set(validated)
    if actual_indices != expected_indices:
        missing = sorted(expected_indices - actual_indices)
        extra = sorted(actual_indices - expected_indices)
        raise CompetitionSubmissionError(
            "class_mapping must contain contiguous indices starting at zero; "
            f"missing={missing}, extra={extra}."
        )

    names = list(validated.values())
    if len(set(names)) != len(names):
        raise CompetitionSubmissionError(
            "class_mapping contains duplicate class names."
        )
    return validated


def _normalize_predictions(
    predictions: Sequence[int] | Sequence[Sequence[int]],
) -> list[list[int]]:
    """Normalize predictions into one ranked class-index list per image."""
    if not predictions:
        raise CompetitionSubmissionError("predictions must not be empty.")

    first = predictions[0]
    if isinstance(first, (int, np.integer)) if _numpy_is_available() else isinstance(
        first, int
    ):
        flat = [int(value) for value in predictions]  # type: ignore[arg-type]
        return [flat]

    normalized: list[list[int]] = []
    for image_index, ranked in enumerate(predictions):  # type: ignore[assignment]
        if isinstance(ranked, (str, bytes)):
            raise CompetitionSubmissionError(
                f"Predictions for image {image_index} must be class indices."
            )
        try:
            values = [int(value) for value in ranked]
        except (TypeError, ValueError) as error:
            raise CompetitionSubmissionError(
                f"Predictions for image {image_index} must contain integers."
            ) from error
        if not values:
            raise CompetitionSubmissionError(
                f"Predictions for image {image_index} must not be empty."
            )
        if len(set(values)) != len(values):
            raise CompetitionSubmissionError(
                f"Predictions for image {image_index} contain duplicate classes."
            )
        normalized.append(values)
    return normalized


def _numpy_is_available() -> bool:
    """Return whether NumPy integer types should be recognized."""
    try:
        import numpy as np  # pylint: disable=import-outside-toplevel

        return isinstance(np.int32(0), int) or True
    except ImportError:
        return False


def _metadata_index(metadata: Any, fallback: int) -> int:
    """Extract a numeric competition index from sample metadata."""
    image_id = getattr(metadata, "image_id", None)
    if image_id is None and isinstance(metadata, Mapping):
        image_id = metadata.get("image_id")
    if image_id is None:
        return fallback

    if isinstance(image_id, int):
        return image_id
    match = _INDEX_SUFFIX_PATTERN.search(str(image_id))
    if match is not None:
        return int(match.group(1))
    return fallback


def format_competition_row(
    predictions: Sequence[int],
    class_mapping: Mapping[int, str],
    test_index: int,
    top_k: int = 5,
) -> str:
    """Format one ILSVRC competition prediction row.

    Args:
        predictions: Ranked predicted class indices, best first.
        class_mapping: Mapping from class index to class name/WNID.
        test_index: Stable competition test-image index.
        top_k: Number of ranked predictions to write.

    Returns:
        A row in ``"<test-index>,<class-1> <class-2> ..."`` format.

    Raises:
        CompetitionSubmissionError: If arguments are invalid.
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise CompetitionSubmissionError("top_k must be a positive integer.")

    mapping = _validate_submission_mapping(class_mapping)
    if len(predictions) < top_k:
        raise CompetitionSubmissionError(
            f"Image {test_index} has {len(predictions)} predictions, but "
            f"top_k={top_k} requires at least {top_k}."
        )

    class_names: list[str] = []
    for rank, class_index in enumerate(predictions):
        if isinstance(class_index, bool):
            raise CompetitionSubmissionError("Predicted class indices must be integers.")
        try:
            normalized_index = int(class_index)
        except (TypeError, ValueError) as error:
            raise CompetitionSubmissionError(
                "Predicted class indices must be integers."
            ) from error
        if normalized_index not in mapping:
            raise CompetitionSubmissionError(
                f"Predicted class index {normalized_index} for image "
                f"{test_index} is absent from class_mapping."
            )
        class_names.append(mapping[normalized_index])

    return f"{test_index},{' '.join(class_names[:top_k])}"


def write_competition_submission(
    path: str | Path,
    predictions: Sequence[int] | Sequence[Sequence[int]],
    class_mapping: Mapping[int, str],
    metadata: Sequence[Any] | None = None,
    top_k: int = 5,
    include_index: bool = True,
) -> Path:
    """Write an ILSVRC competition submission file.

    Args:
        path: Destination CSV file.
        predictions: Either one ranked class-index list per image or a flat
            list containing one predicted class per image.  Flat predictions
            produce a one-class row per image.
        class_mapping: Mapping from class index to class name/WNID.
        metadata: Optional ordered test metadata.  Its ``image_id`` values
            provide numeric competition indices when they end in an integer.
            Metadata order is preserved exactly.
        top_k: Number of ranked predictions to write.  The competition
            protocol uses five.
        include_index: If true, include the test-image index as the first CSV
            field.

    Returns:
        The path to the written submission.

    Raises:
        CompetitionSubmissionError: If the inputs are inconsistent or the
            destination cannot be written.
    """
    output_path = Path(path)
    normalized = _normalize_predictions(predictions)
    mapping = _validate_submission_mapping(class_mapping)

    if metadata is not None:
        if len(metadata) != len(normalized):
            raise CompetitionSubmissionError(
                f"metadata has {len(metadata)} entries but predictions has "
                f"{len(normalized)} entries."
            )

    rows: list[tuple[int | str, str]] = []
    for image_position, ranked_predictions in enumerate(normalized):
        if metadata is None:
            test_index = image_position
        else:
            test_index = _metadata_index(metadata[image_position], image_position)
        if include_index:
            first_field: int | str = test_index
        else:
            first_field = ""
        rows.append(
            (
                first_field,
                format_competition_row(
                    ranked_predictions, mapping, test_index, top_k
                ).split(",", maxsplit=1)[1],
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if include_index:
                writer.writerow(["index", "predictions"])
            for first_field, ranked_names in rows:
                writer.writerow([first_field, ranked_names])
        os.replace(temporary_path, output_path)
    except OSError as error:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise CompetitionSubmissionError(
            f"Unable to write competition submission to {output_path}: {error}"
        ) from error

    return output_path


def write_submission(
    path: str | Path,
    predictions: Sequence[int] | Sequence[Sequence[int]],
    class_mapping: Mapping[int, str],
    metadata: Sequence[Any] | None = None,
    top_k: int = 5,
) -> Path:
    """Compatibility wrapper for :func:`write_competition_submission`."""
    return write_competition_submission(
        path=path,
        predictions=predictions,
        class_mapping=class_mapping,
        metadata=metadata,
        top_k=top_k,
    )


def write_predictions(
    path: str | Path,
    predictions: Sequence[int] | Sequence[Sequence[int]],
    class_mapping: Mapping[int, str],
    metadata: Sequence[Any] | None = None,
    top_k: int = 5,
) -> Path:
    """Alias for :func:`write_competition_submission`."""
    return write_competition_submission(
        path=path,
        predictions=predictions,
        class_mapping=class_mapping,
        metadata=metadata,
        top_k=top_k,
    )


def validate_competition_submission(
    path: str | Path,
    class_mapping: Mapping[int, str],
    expected_num_images: int | None = None,
    top_k: int = 5,
) -> dict[str, int]:
    """Validate a generated competition submission.

    Args:
        path: Submission CSV path.
        class_mapping: Expected index-to-class-name mapping.
        expected_num_images: Optional expected number of prediction rows.
        top_k: Required number of ranked class names per row.

    Returns:
        A dictionary containing the number of rows and classes per row.

    Raises:
        CompetitionSubmissionError: If the file is malformed or inconsistent.
    """
    submission_path = Path(path)
    mapping = _validate_submission_mapping(class_mapping)
    valid_names = set(mapping.values())

    try:
        with submission_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
    except OSError as error:
        raise CompetitionSubmissionError(
            f"Unable to read competition submission {submission_path}: {error}"
        ) from error

    if rows and rows[0][:2] == ["index", "predictions"]:
        rows = rows[1:]
    if not rows:
        raise CompetitionSubmissionError(
            f"Competition submission {submission_path} contains no predictions."
        )

    for row_number, row in enumerate(rows, start=1):
        if len(row) != 2:
            raise CompetitionSubmissionError(
                f"Row {row_number} in {submission_path} must contain exactly "
                "two fields."
            )
        names = row[1].split()
        if len(names) != top_k:
            raise CompetitionSubmissionError(
                f"Row {row_number} in {submission_path} contains {len(names)} "
                f"classes; expected {top_k}."
            )
        if len(set(names)) != len(names):
            raise CompetitionSubmissionError(
                f"Row {row_number} in {submission_path} contains duplicate classes."
            )
        unknown = sorted(set(names) - valid_names)
        if unknown:
            raise CompetitionSubmissionError(
                f"Row {row_number} in {submission_path} contains unknown "
                f"classes: {unknown}."
            )

    if expected_num_images is not None and len(rows) != expected_num_images:
        raise CompetitionSubmissionError(
            f"Competition submission {submission_path} contains {len(rows)} "
            f"rows; expected {expected_num_images}."
        )

    return {"num_images": len(rows), "classes_per_image": top_k}