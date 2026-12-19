import cv2
import json
import pandas as pd
import numpy as np
from sputum_colour import roi_logging, data_loading, colour_norm, colour_logging
import os
from sputum_colour.performance import (
    configure_performance_logging,
    measure_each,
    monitored,
)


def main(
    sample_range,
    seed=16,
    results_dir="/Users/ameliecoy/GitRepos/sputum-colour/results",
):

    configure_performance_logging(results_dir)

    cv2.setRNGSeed(seed)

    paths_df = pd.read_csv("../files/paths.csv")
    target_image_path = paths_df[paths_df["path_type"] == "target_image_raw"].iloc[0][
        "path"
    ]
    dst_image, dst_image_grey = data_loading.imread_compatible(target_image_path)

    dir_path = f"{results_dir}/transformed_images"
    num_images_available = len(os.listdir(dir_path))

    all_metadata = json.load(open(f"{results_dir}/metadata.json"))
    eval_paths_df = pd.read_csv("../files/roi_eval_subset.csv")
    eval_subset_filenames = eval_paths_df["filename"].values

    if sample_range == None:
        sample_range_list = range(0, num_images_available)
    elif type(sample_range) == tuple:
        sample_range_list = range(sample_range[0], sample_range[1])
    elif type(sample_range) == list:
        sample_range_list = sample_range
    else:
        raise roi_logging.ROIPipelineError("Sample range not valid.")

    # Build a 256-value float32 lookup table once for sRGB/P3 to linear RGB conversion
    linear_conversion_lut = np.arange(256, dtype=np.float32) / 255.0
    linear_conversion_lut = np.where(
        linear_conversion_lut <= 0.04045,
        linear_conversion_lut / 12.92,
        np.power((linear_conversion_lut + 0.055) / 1.055, 2.4),
    )

    display_p3_to_srgb = np.array(
        [
            [1.2249, -0.2247, 0.0],
            [-0.0420, 1.0419, 0.0],
            [-0.0197, -0.0786, 1.0979],
        ],
        dtype=np.float32,
    )

    for i in measure_each(sample_range_list, "stage2.image"):
        filename = all_metadata[f"image_{i}.jpg"]["filename"]

        src_image, src_image_grey = data_loading.imread_compatible(
            f"{dir_path}/image_{i}.jpg"
        )

        if type(src_image) is not np.ndarray:
            roi_logging.roi_error_fallback(
                "Error",
                "No transformed image available for stage2 to use (stage1 might have failed).",
                2,
                results_dir,
                filename,
                i,
                eval_subset_filenames,
            )
            continue

        colour_profile = all_metadata[f"image_{i}.jpg"]["colour_profile"]
        if colour_profile != "Display P3" and colour_profile != "Fallback sRGB":
            colour_logging.colour_error_fallback(
                "Error",
                "Image colour profile not handled",
                3,
                results_dir,
                filename,
                i,
                eval_subset_filenames,
            )
            continue

        # Convert to linear P3/sRGB
        linear_src_image = cv2.LUT(src_image, linear_conversion_lut)

        # NOTE - DON'T convert linear P3 to linear sRGB - do this at the end for max precision

        cont_img, grey_card_ref_levels, warnings_list = colour_norm.grey_card_sample(
            linear_src_image, src_image_grey
        )

        error_flag = False
        for msg_type, msg in warnings_list:
            if msg_type == "Warning":
                colour_logging.colour_error_fallback(
                    "Warning",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                )
            elif msg_type == "Error":
                colour_logging.colour_error_fallback(
                    "Error",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                )
                error_flag = True
        if error_flag == True:
            continue

        illumination_models, board_ref_levels, board_pixels, warnings_list = (
            colour_norm.fit_illumination_models(linear_src_image, seed)
        )

        error_flag = False
        for msg_type, msg in warnings_list:
            if msg_type == "Warning":
                colour_logging.colour_error_fallback(
                    "Warning",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                    board_pixels,
                )
            elif msg_type == "Error":
                colour_logging.colour_error_fallback(
                    "Error",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                    board_pixels,
                )
                error_flag = True
        if error_flag == True:
            continue

        flat_field_corrected_image, warnings_list = colour_norm.flat_field_correct(
            illumination_models, board_ref_levels, linear_src_image
        )

        error_flag = False
        for msg_type, msg in warnings_list:
            if msg_type == "Warning":
                colour_logging.colour_error_fallback(
                    "Warning",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                    board_pixels,
                    flat_field_corrected_image,
                )
            elif msg_type == "Error":
                colour_logging.colour_error_fallback(
                    "Error",
                    msg,
                    3,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    cont_img,
                    board_pixels,
                    flat_field_corrected_image,
                )
                error_flag = True
        if error_flag == True:
            continue

        # print('are corrected and non the same?', np.all(flat_field_corrected_image == linear_src_image))

        normalised_image = colour_norm.tone_normalisation(
            flat_field_corrected_image, grey_card_ref_levels, board_ref_levels
        )

        colour_profile = all_metadata[f"image_{i}.jpg"]["colour_profile"]
        if colour_profile == "Display P3":
            linear_p3 = np.ascontiguousarray(normalised_image[:, :, ::-1])
            linear_rgb = linear_p3 @ display_p3_to_srgb.T
            linear_rgb_norm = np.ascontiguousarray(linear_rgb[:, :, ::-1])

        else:
            linear_rgb_norm = normalised_image

        output_linear = np.clip(linear_rgb_norm, 0.0, 1.0)
        output_srgb = np.where(
            output_linear <= 0.0031308,
            12.92 * output_linear,
            1.055 * np.power(output_linear, 1.0 / 2.4) - 0.055,
        )

        output_uint8 = np.rint(output_srgb * 255).astype(np.uint8)

        colour_logging.save_colour_stage_3_results(
            results_dir,
            filename,
            i,
            eval_subset_filenames,
            cont_img,
            board_pixels,
            flat_field_corrected_image * 255,
            output_uint8,
        )
