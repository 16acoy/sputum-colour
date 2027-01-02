from sputum_colour import data_loading, register_images, roi_logging
import cv2
from cv2 import imwrite, polylines
import json

# import dvc.api
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import numpy as np

from sputum_colour.performance import (
    configure_performance_logging,
    measure_each,
    monitored,
)


@monitored
def main(
    sample_range,
    crop,
    descriptor_type,
    orb_fast_n,
    orb_fast_threshold,
    orb_harris_k,
    filter_out_clumps,
    clump_dist,
    clump_num_close,
    feature_location_constraint,
    feature_match_max_distance,
    feature_match_max_ratio,
    feature_match_cross_check,
    ransac_min_samples,
    ransac_residual_threshold,
    ransac_max_trials,
    warp_order,
    seed=16,
    results_dir="/Users/ameliecoy/GitRepos/sputum-colour/results",
    reg_method="feature_detection",
):
    configure_performance_logging(results_dir)

    cv2.setRNGSeed(seed)

    (dst_image, dst_image_grey), all_files, all_metadata = (
        data_loading.data_collection()
    )

    dst_image_grey_processed = register_images.pre_process_image(dst_image_grey)

    eval_paths_df = pd.read_csv("../files/roi_eval_subset.csv")
    eval_subset_filenames = eval_paths_df["filename"].values

    if sample_range == None:
        sample_range_list = range(0, len(all_files))
    elif type(sample_range) == tuple:
        sample_range_list = range(sample_range[0], sample_range[1])
    elif type(sample_range) == list:
        sample_range_list = sample_range
    else:
        raise roi_logging.ROIPipelineError("Sample range not valid.")

    for i in measure_each(sample_range_list, "stage1.image"):
        filename = all_metadata[f"image_{i}.jpg"]["filename"]
        file_pair = all_files[i]
        src_image = file_pair[0]
        src_image_grey = file_pair[1]

        src_image_grey_processed = register_images.pre_process_image(src_image_grey)
        transformed_image = None
        num_keypoints = None
        avg_num_of_matches_per_dst_keypoint = None
        fig = None

        if reg_method == "intensity":
            # Deprecated method - should be used for research only
            raise roi_logging.ROIPipelineError(
                "reg_method = 'intensity' is a deprecated method. Switch to 'feature_detection'."
            )

            img1 = dst_image_grey_processed.astype(np.float32) / 255.0
            img2 = src_image_grey_processed.astype(np.float32) / 255.0
            mapper = cv2.reg.MapperGradProj()
            mapper_pyramid = cv2.reg.MapperPyramid(mapper)
            transform_model = mapper_pyramid.calculate(img1, img2)
            print("Is transform model none?: ", transform_model == None)
            print(type(transform_model))

            # Projective transform of the COLOUR image
            transformed_image = transform_model.inverseWarp(src_image)

            fig, ax = plt.subplots()
            ax.imshow(cv2.cvtColor(src_image, cv2.COLOR_BGR2RGB))
            ax.set_title("Original Image")

            fig, ax = plt.subplots()
            ax.imshow(cv2.cvtColor(transformed_image, cv2.COLOR_BGR2RGB))
            ax.set_title("Registered Image")

        elif reg_method == "feature_detection":
            (
                _,
                _,
                num_keypoints,
                avg_num_of_matches_per_dst_keypoint,
                fig,
                transform_matrix,
                warnings_list,
            ) = register_images.feature_match(
                src_image_grey_processed,
                dst_image_grey_processed,
                crop,
                descriptor_type,
                orb_fast_n,
                orb_fast_threshold,
                orb_harris_k,
                filter_out_clumps,
                clump_dist,
                clump_num_close,
                feature_location_constraint,
                seed,
            )

            error_flag = False
            for msg_type, msg in warnings_list:
                if msg_type == "Warning":
                    roi_logging.roi_error_fallback(
                        "Warning",
                        msg,
                        1,
                        results_dir,
                        filename,
                        i,
                        eval_subset_filenames,
                        num_keypoints=num_keypoints,
                        avg_num_of_matches_per_dst_keypoint=(
                            avg_num_of_matches_per_dst_keypoint
                        ),
                    )
                elif msg_type == "Error":
                    # DO not pass transform matrix yet until homography is checked
                    roi_logging.roi_error_fallback(
                        "Error",
                        msg,
                        1,
                        results_dir,
                        filename,
                        i,
                        eval_subset_filenames,
                        num_keypoints=num_keypoints,
                        avg_num_of_matches_per_dst_keypoint=(
                            avg_num_of_matches_per_dst_keypoint
                        ),
                    )
                    error_flag = True
            if error_flag == True:
                continue

            valid_homography_flag, warnings_list = register_images.validate_homography(
                transform_matrix, src_image.shape
            )

            error_flag = False
            for msg_type, msg in warnings_list:
                if msg_type == "Warning":
                    roi_logging.roi_error_fallback(
                        "Warning",
                        msg,
                        1,
                        results_dir,
                        filename,
                        i,
                        eval_subset_filenames,
                        num_keypoints=num_keypoints,
                        avg_num_of_matches_per_dst_keypoint=(
                            avg_num_of_matches_per_dst_keypoint
                        ),
                        feature_match_fig=fig,
                        transformed_image=transformed_image,
                        transform_model=transform_matrix,
                        valid_homography_flag=valid_homography_flag,
                    )
                elif msg_type == "Error":
                    # Currently only if projective denom check has failed - still do not pass transformed image to be saved!!
                    roi_logging.roi_error_fallback(
                        "Error",
                        msg,
                        1,
                        results_dir,
                        filename,
                        i,
                        eval_subset_filenames,
                        num_keypoints=num_keypoints,
                        avg_num_of_matches_per_dst_keypoint=(
                            avg_num_of_matches_per_dst_keypoint
                        ),
                        feature_match_fig=fig,
                        valid_homography_flag=valid_homography_flag,
                    )
                    error_flag = True
            if error_flag == True:
                continue

            # Projective transform of the COLOUR images
            transformed_image, transform_model = register_images.transform(
                transform_matrix,
                src_image,
                dst_image,
            )

            ################################
            # SUCCESSFUL PIPELINE COMPLETED
            ################################

            # Draw rough tube box onto transformed image for eval check
            paths_df = pd.read_csv("../files/paths.csv")
            rough_target_mask_path = paths_df[
                paths_df["path_type"] == "target_tube_bounding_box_ann"
            ].iloc[0]["path"]
            rough_target_mask_df = data_loading.load_label_json_file(
                rough_target_mask_path
            )
            rough_target_mask_row = rough_target_mask_df.iloc[0]
            x_points = rough_target_mask_row["regions"][0]["shape_attributes"][
                "all_points_x"
            ]
            y_points = rough_target_mask_row["regions"][0]["shape_attributes"][
                "all_points_y"
            ]
            point_array = data_loading.get_point_array(x_points, y_points)
            transformed_image_copy = transformed_image.copy()
            transformed_image_copy = polylines(
                transformed_image_copy, [point_array], isClosed=True, color=(0, 0, 255)
            )

            # Save all eval metrics, generated pipeline artifacts, and log file
            roi_logging.save_roi_stage_1_results(
                results_dir,
                filename,
                i,
                eval_subset_filenames,
                num_keypoints,
                avg_num_of_matches_per_dst_keypoint,
                fig,
                transformed_image,
                transformed_image_copy,
                transform_model,
                valid_homography_flag,
            )

    # Save metadata into metadata.json file in results_dir
    saveable_metadata = {
        key: {
            k: v.isoformat() if isinstance(v, pd.Timestamp) else v
            for k, v in values.items()
        }
        for key, values in all_metadata.items()
    }
    with open(f"{results_dir}/metadata.json", "w") as file:
        json.dump(saveable_metadata, file)


if __name__ == "__main__":
    # params = dvc.api.params_show()
    # sample_range = params['sample_range'] # (x, y) for range of all images that we want to process, or None if want to use all
    main(
        sample_range=None,
        reg_method=None,
        crop=None,
        descriptor_type=None,
        orb_fast_n=None,
        orb_fast_threshold=None,
        orb_harris_k=None,
        feature_location_constraint=None,
        feature_match_max_distance=None,
        feature_match_max_ratio=None,
        feature_match_cross_check=None,
        ransac_min_samples=None,
        ransac_residual_threshold=None,
        ransac_max_trials=None,
        warp_order=None,
        seed=16,
        results_dir="/Users/ameliecoy/GitRepos/sputum-colour/results",
    )
