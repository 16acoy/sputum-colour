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

    # Build a 256-value float32 lookup table once for sRGB to linear RGB conversion
    rgb_conversion_lut = np.arange(256, dtype=np.float32) / 255.0
    rgb_conversion_lut = np.where(
        rgb_conversion_lut <= 0.04045,
        rgb_conversion_lut / 12.92,
        np.power((rgb_conversion_lut + 0.055) / 1.055, 2.4),
    )

    for i in measure_each(sample_range_list, "stage2.image"):
        filename = all_metadata[f"image_{i}.jpg"]["filename"]
        site = all_metadata[f"image_{i}.jpg"]["site"]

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

        # Convert sRGB image to linear RGB
        linear_rgb_src_image = cv2.LUT(src_image, rgb_conversion_lut)

        cont_img, grey_card_ref_levels, warnings_list = colour_norm.grey_card_sample(
            linear_rgb_src_image, src_image_grey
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

        illumination_models, board_ref_levels = colour_norm.fit_illumination_models(
            linear_rgb_src_image, seed
        )

        # colour_norm.flat_field_correct(r/g/b1, r/g/b2)
        # colour_norm.tone_normalisation()
