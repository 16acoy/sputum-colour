import pandas as pd
from cv2 import imwrite, polylines
import pickle
from sputum_colour import data_loading
import json


class ColourPipelineError(Exception):
    """Exception raised for global pipeline error scenarios."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


def colour_error_fallback(
    error_type,
    error_message,
    stage,
    results_dir,
    filename,
    image_num,
    eval_subset_filenames,
    cont_img=None,
    board_pixels=None,
    flat_field_corrected_image=None,
    tone_normalised_image=None,
):

    if error_type == "Error":
        if stage == 3:
            save_colour_stage_3_results(
                results_dir,
                filename,
                image_num,
                eval_subset_filenames,
                cont_img,
                board_pixels,
                flat_field_corrected_image,
                tone_normalised_image,
            )

        elif stage == 4:
            save_colour_stage_4_results(
                results_dir,
                filename,
                image_num,
                eval_subset_filenames,
                cont_img,
                board_pixels,
                flat_field_corrected_image,
                tone_normalised_image,
            )

    # Write to log file indicating the error- using error_type, error_message params
    log_path = f"{results_dir}/log_files/log_file.json"
    if error_type == "Warning":
        log_message = f"WARNING: {error_message}"
    elif error_type == "Error":
        log_message = f"ERROR: {error_message}"
    else:
        return

    try:
        with open(log_path, "r") as file:
            log_data = json.load(file)
    except FileNotFoundError:
        log_data = {}

    log_data.setdefault(filename, []).append(log_message)
    with open(log_path, "w") as file:
        json.dump(log_data, file, indent=2)


##################


def save_colour_stage_3_results(
    results_dir,
    filename,
    image_num,
    eval_subset_filenames,
    cont_img=None,
    board_pixels=None,
    flat_field_corrected_image=None,
    tone_normalised_image=None,
):
    """Any None values indicate a failure before/at this pipeline stage"""
    # Save eval metrics and images to results dir for this image

    """
    eval_metrics_df = pd.DataFrame(
        [
            {
                "TBC": 'TBC',

            }
        ]
    )
    eval_metrics_df.to_csv(
        f"{results_dir}/intermediate_results/eval_results_stage3_{filename}.csv",
        index=False,
    )
    """
    if cont_img is not None:
        success = imwrite(
            f"{results_dir}/contours/image_{image_num}.jpg",
            cont_img,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")

    if board_pixels is not None:
        success = imwrite(
            f"{results_dir}/board_pixels/image_{image_num}.jpg",
            board_pixels,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")

    if flat_field_corrected_image is not None:
        success = imwrite(
            f"{results_dir}/flat_field_corrected_images/image_{image_num}.jpg",
            flat_field_corrected_image,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")

    if tone_normalised_image is not None:
        success = imwrite(
            f"{results_dir}/tone_normalised_images/image_{image_num}.jpg",
            tone_normalised_image,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")


def save_colour_stage_4_results():
    pass
