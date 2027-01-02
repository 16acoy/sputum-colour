"""Aggregate per-photo evaluation metrics for the pipeline."""

import json
import tempfile
from pathlib import Path

import pandas as pd

from sputum_colour.performance import configure_performance_logging, monitored


_ALGORITHM_BASED_MESSAGES = (
    "Cannot infer the missing source feature: affine RANSAC found fewer than three valid matches",
    "Cannot create a pseudo-feature because no source descriptors were detected",
    "Cannot match the inferred source feature because the corresponding destination clump has no keypoints",
    "No destination feature matched the inferred source feature",
    "did not return a valid inlier mask",
    "At least four correspondences must be inliers in 2 or more RANSAC runs to estimate a homography",
    "Could not estimate a homography from consensus inliers",
    "Cannot infer the missing source feature: RANSAC inliers are missing from adjacent clumps",
    "Multiple cells with no projective RANSAC matches",
    "Failed matrix validity",
    "Failed projective denominator",
    "Failed transformed corners",
    "Failed convexity",
    "Failed area ratio",
    "Failed black area check",
    "No hough lines detected at all (case 1)",
    "No hough lines detected at all (case 2)",
    "No hough lines detected in region mask (case 1)",
    "No hough lines detected in region mask (case 2)",
    "No vertical hough lines detected in region mask",
    "No horizontal hough lines detected in region mask",
    "No valid vertical line PAIRS found at expected distance",
    "No valid horizontal line PAIRS found at expected distance",
    "No valid test tube bounding box identified",
)

_PHOTOGRAPHY_BASED_MESSAGES = (
    "Cannot infer the missing source feature: no matches were found in the other clumps",
    "Cannot infer the missing source feature: at least three matches are required for affine RANSAC",
    "Failed projective denominator",
    "Multiple cells with no projective ORB features detected (after clump removal)",
)


def _matches_any_message(message, known_messages):
    normalized_message = message.casefold()
    return any(known.casefold() in normalized_message for known in known_messages)


def _collect_log_metrics(log_data):
    counts = {
        "algorithm_warnings": 0,
        "algorithm_errors": 0,
        "photography_warnings": 0,
        "photography_errors": 0,
    }
    images_with_errors = set()

    for filename, messages in log_data.items():
        for message in messages:
            normalized_message = message.lstrip().casefold()
            is_warning = normalized_message.startswith("warning:")
            is_error = normalized_message.startswith("error:")
            if is_error:
                images_with_errors.add(filename)

            if is_warning and _matches_any_message(message, _ALGORITHM_BASED_MESSAGES):
                counts["algorithm_warnings"] += 1
            elif is_error and _matches_any_message(message, _ALGORITHM_BASED_MESSAGES):
                counts["algorithm_errors"] += 1

            if is_warning and _matches_any_message(
                message, _PHOTOGRAPHY_BASED_MESSAGES
            ):
                counts["photography_warnings"] += 1
            elif is_error and _matches_any_message(
                message, _PHOTOGRAPHY_BASED_MESSAGES
            ):
                counts["photography_errors"] += 1

    counts["images_with_errors"] = len(images_with_errors)
    return counts


@monitored
def _average_stage_metrics(intermediate_results_dir: Path, stage: int) -> pd.Series:
    """Average each metric across the per-photo CSVs for one pipeline stage."""
    csv_paths = sorted(
        intermediate_results_dir.glob(f"eval_results_stage{stage}_*.csv")
    )
    if not csv_paths:
        raise FileNotFoundError(
            f"No stage{stage} evaluation CSVs found in {intermediate_results_dir}"
        )

    frames = []
    expected_columns = None
    for csv_path in csv_paths:
        frame = pd.read_csv(csv_path)
        if frame.empty or frame.columns.empty:
            raise ValueError(f"Evaluation CSV has no metrics: {csv_path}")
        if expected_columns is None:
            expected_columns = frame.columns
        elif not frame.columns.equals(expected_columns):
            raise ValueError(f"Metric columns do not match in {csv_path}")

        # Older stage-2 fallback calls could serialize a Matplotlib Figure as a
        # metric; treat that known artifact as missing while rejecting other text.
        legacy_figures = frame.apply(
            lambda column: (
                column.astype("string")
                .str.fullmatch(r"Figure\(\d+x\d+\)")
                .fillna(False)
            )
        )
        frame = frame.mask(legacy_figures)
        frames.append(frame.apply(pd.to_numeric, errors="raise"))

    metrics = pd.concat(frames, ignore_index=True)
    averages = metrics.mean()
    averages.index = [f"stage{stage}_{column}_mean" for column in averages.index]
    return averages


@monitored
def main(results_dir):
    """Write the pipeline's averaged evaluation metrics and clear intermediates."""
    if results_dir is None:
        results_path = Path(__file__).resolve().parents[2] / "results"
    else:
        results_path = Path(results_dir)

    configure_performance_logging(results_path)

    intermediate_results_dir = results_path / "intermediate_results"
    if not intermediate_results_dir.is_dir():
        raise FileNotFoundError(
            f"Intermediate results directory does not exist: {intermediate_results_dir}"
        )

    stage1_averages = _average_stage_metrics(intermediate_results_dir, stage=1)
    stage2_averages = _average_stage_metrics(intermediate_results_dir, stage=2)
    final_metrics = pd.DataFrame(
        [{**stage1_averages.to_dict(), **stage2_averages.to_dict()}]
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=results_path,
        suffix=".tmp",
        delete=False,
    ) as temporary_file:
        temporary_path = Path(temporary_file.name)

    try:
        final_metrics.to_csv(temporary_path, index=False)
        temporary_path.replace(results_path / "eval_results.csv")
    finally:
        temporary_path.unlink(missing_ok=True)

    # Remove intermediate files if desired
    # for path in intermediate_results_dir.iterdir():
    # if path.is_file():
    # path.unlink()
    # Collect reporting metrics and consolidate the JSON log into a readable report.
    log_path = results_path / "log_files" / "log_file.json"
    log_data = {}
    if log_path.is_file():
        with log_path.open(encoding="utf-8") as log_file:
            log_data = json.load(log_file)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_metrics = _collect_log_metrics(log_data)
    log_lines = [
        "Sputum Colour Pipeline - Evaluation Log",
        "=" * 43,
        "",
        f"Algorithm-based warnings: {log_metrics['algorithm_warnings']}",
        f"Algorithm-based errors: {log_metrics['algorithm_errors']}",
        f"Photography-based warnings: {log_metrics['photography_warnings']}",
        f"Photography-based errors: {log_metrics['photography_errors']}",
        f"Total images with at least one ERROR: {log_metrics['images_with_errors']}",
        "",
    ]
    for filename, messages in log_data.items():
        log_lines.append(filename)
        log_lines.extend(f"- {message}" for message in messages)
        log_lines.append("")

    (results_path / "log_files" / "log_file.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )
    # if log_path.is_file():
    # log_path.unlink()

    return final_metrics


if __name__ == "__main__":
    main()
