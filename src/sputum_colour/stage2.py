from sputum_colour import data_loading, edge_line_detection, tube_roi_extraction
import cv2
import numpy as np
import os
import pandas as pd
import json
from cv2 import imwrite, line

from sputum_colour.performance import (
    configure_performance_logging,
    measure_each,
    monitored,
)

from sputum_colour import roi_logging


@monitored
def main(
    sample_range,
    blur_ksize,
    edge_detector_type,
    canny_L2gradient,
    canny_threshold1,
    canny_threshold2,
    canny_aperture_size,
    dog_param1,
    hough_shape,
    hough_line_rho,
    hough_line_theta,
    hough_line_threshold_vert_lines,
    hough_line_threshold_hor_lines,
    hough_line_min_line_length,
    hough_line_max_line_gap,
    hough_circle_param1,
    orientation_tolerance_angles,
    test_tube_vert_t_low,
    test_tube_vert_t_high,
    test_tube_hor_t_low,
    test_tube_hor_t_high,
    valid_line_filtering_method,
    results_dir="/Users/ameliecoy/GitRepos/sputum-colour/results",
    seed=16,
    eval_mode=True,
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

    for i in measure_each(sample_range_list, "stage2.image"):
        filename = all_metadata[f"image_{i}.jpg"]["filename"]
        site = all_metadata[f"image_{i}.jpg"]["site"]

        src_image, src_image_grey = data_loading.imread_compatible(
            f"{dir_path}/image_{i}.jpg"
        )

        print("reached after reading tranformed image")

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

        # Get the rough dst image masks
        tube_target_mask, card_target_mask = data_loading.get_rough_masks(dst_image)

        edges_image = edge_line_detection.edge_detect(
            src_image_grey,
            blur_ksize=blur_ksize,
            edge_detector_type=edge_detector_type,
            canny_L2gradient=canny_L2gradient,
            canny_threshold1=canny_threshold1,
            canny_threshold2=canny_threshold2,
            canny_aperture_size=canny_aperture_size,
        )

        print("reached after edge detection")

        (
            lines_in_tube_mask_vert,
            lines_in_tube_mask_hor,
            lines_in_tube_mask,
            num_lines_total,
            warnings_list,
        ) = edge_line_detection.hough_detect_for_test_tube(
            edges_image,
            tube_target_mask,
            hough_shape=hough_shape,
            rho=hough_line_rho,
            theta=hough_line_theta,
            hough_line_threshold_vert_lines=hough_line_threshold_vert_lines,
            hough_line_threshold_hor_lines=hough_line_threshold_hor_lines,
            min_line_length=hough_line_min_line_length,
            max_line_gap=hough_line_max_line_gap,
            src_image=src_image_grey,
        )
        num_lines_in_tube_mask = len(lines_in_tube_mask)

        # Draw hough lines on image for eval
        print("reached after hough lines")
        lines_image = src_image.copy()
        for linee in lines_in_tube_mask:
            x1, y1, x2, y2 = linee.tolist()
            lines_image = line(lines_image, (x1, y1), (x2, y2), (0, 0, 255))

        error_flag = False
        for msg_type, msg in warnings_list:
            if msg_type == "Warning":
                roi_logging.roi_error_fallback(
                    "Warning",
                    msg,
                    2,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    edges_image=edges_image,
                    num_lines_total=num_lines_total,
                    lines_image=lines_image,
                    num_lines_in_tube_mask=num_lines_in_tube_mask,
                )
            elif msg_type == "Error":
                roi_logging.roi_error_fallback(
                    "Error",
                    msg,
                    2,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    edges_image=edges_image,
                    num_lines_total=num_lines_total,
                    lines_image=lines_image,
                    num_lines_in_tube_mask=num_lines_in_tube_mask,
                )
                error_flag = True
        if error_flag == True:
            continue

        (
            src_midpoint_pixel,
            num_vert_lines,
            num_hor_lines,
            vert_lines_fig,
            hor_lines_fig,
            warnings_list,
        ) = tube_roi_extraction.get_valid_tube_midpoint(
            src_image_grey,
            lines_in_tube_mask_vert,
            lines_in_tube_mask_hor,
            orientation_tolerance_angles,
            test_tube_vert_t_low,
            test_tube_vert_t_high,
            test_tube_hor_t_low,
            test_tube_hor_t_high,
            valid_line_filtering_method,
        )

        print("reached after tube detection")

        error_flag = False
        for msg_type, msg in warnings_list:
            if msg_type == "Warning":
                roi_logging.roi_error_fallback(
                    "Warning",
                    msg,
                    2,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    edges_image=edges_image,
                    num_lines_total=num_lines_total,
                    lines_image=lines_image,
                    num_lines_in_tube_mask=num_lines_in_tube_mask,
                    num_vert_lines=num_vert_lines,
                    vert_lines_fig=vert_lines_fig,
                    num_hor_lines=num_hor_lines,
                    hor_lines_fig=hor_lines_fig,
                )
            elif msg_type == "Error":
                roi_logging.roi_error_fallback(
                    "Error",
                    msg,
                    2,
                    results_dir,
                    filename,
                    i,
                    eval_subset_filenames,
                    edges_image=edges_image,
                    num_lines_total=num_lines_total,
                    lines_image=lines_image,
                    num_lines_in_tube_mask=num_lines_in_tube_mask,
                    num_vert_lines=num_vert_lines,
                    vert_lines_fig=vert_lines_fig,
                    num_hor_lines=num_hor_lines,
                    hor_lines_fig=hor_lines_fig,
                )
                error_flag = True
        if error_flag == True:
            continue

        # Translate the ROI-in-tube basic mask to the correct position in the src image
        translated_mask = tube_roi_extraction.tube_to_tube_translate(
            src_midpoint_pixel, dst_image
        )

        # ROI extraction on COLOUR image
        final_roi_on_image = tube_roi_extraction.final_roi_extraction(
            src_image, translated_mask
        )  # Could also inverse transform this back if want to visualise

        # Evaluate final similarities to ground truth label annotations
        inverse_transformed_mask, warnings_list = (
            tube_roi_extraction.transform_predicted_roi(
                f"{results_dir}/transform_model_objects/image_{i}.pkl",
                translated_mask,
            )
        )
        if len(warnings_list) > 0:
            # Only warning from bad loading of transform model for inverting + eval metrics
            msg = warnings_list[0]
            roi_logging.roi_error_fallback(
                "Warning",
                msg,
                2,
                results_dir,
                filename,
                i,
                eval_subset_filenames,
                edges_image=edges_image,
                num_lines_total=num_lines_total,
                lines_image=lines_image,
                num_lines_in_tube_mask=num_lines_in_tube_mask,
                num_vert_lines=num_vert_lines,
                vert_lines_fig=vert_lines_fig,
                num_hor_lines=num_hor_lines,
                hor_lines_fig=hor_lines_fig,
            )

        else:
            if eval_mode == True:
                roi_ground_truth_label, warnings_list = (
                    data_loading.get_roi_ground_truth_label(
                        filename, site, src_image, paths_df
                    )
                )

                if len(warnings_list) > 0:
                    msg = warnings_list[0][1]
                    roi_logging.roi_error_fallback(
                        "Error",
                        msg,
                        2,
                        results_dir,
                        filename,
                        i,
                        eval_subset_filenames,
                        edges_image=edges_image,
                        num_lines_total=num_lines_total,
                        lines_image=lines_image,
                        num_lines_in_tube_mask=num_lines_in_tube_mask,
                        num_vert_lines=num_vert_lines,
                        vert_lines_fig=vert_lines_fig,
                        num_hor_lines=num_hor_lines,
                        hor_lines_fig=hor_lines_fig,
                    )
                    continue

                jaccard, dice = tube_roi_extraction.get_final_eval_metrics(
                    inverse_transformed_mask, roi_ground_truth_label
                )

        ###############################
        # SUCCESSFUL PIPELINE COMPLETED
        ###############################

        # Save final results, generated pipelines artifacts, and log file

        # First args are all total found as described
        # num_vert_lines and num_hor_lines are VALID LINE nums/figs from PAIRS
        # figs are valid lines for chosen BOUNDING BOX
        roi_logging.save_roi_stage_2_results(
            results_dir,
            filename,
            i,
            eval_subset_filenames,
            edges_image,
            num_lines_total,
            lines_image,
            num_lines_in_tube_mask,
            num_vert_lines,
            vert_lines_fig,
            num_hor_lines,
            hor_lines_fig,
            final_roi_on_image,
            inverse_transformed_mask,
            jaccard,
            dice,
        )


if __name__ == "__main__":
    main(
        sample_range=None,
        blur_ksize=None,
        edge_detector_type=None,
        canny_L2gradient=None,
        canny_threshold1=None,
        canny_threshold2=None,
        canny_aperture_size=None,
        dog_param1=None,
        hough_shape=None,
        hough_line_rho=None,
        hough_line_theta=None,
        hough_line_threshold_vert_lines=None,
        hough_line_threshold_hor_lines=None,
        hough_line_min_line_length=None,
        hough_line_max_line_gap=None,
        hough_circle_param1=None,
        orientation_tolerance_angles=None,
        test_tube_vert_t_low=None,
        test_tube_vert_t_high=None,
        test_tube_hor_t_low=None,
        test_tube_hor_t_high=None,
        valid_line_filtering_method=None,
        results_dir="/results",
        seed=16,
    )
