import pandas as pd
from cv2 import imwrite, polylines
import pickle
from sputum_colour import data_loading
import json


class ROIPipelineError(Exception):
    """Exception raised for global pipeline error scenarios."""

    def __init__(self, message):
        self.message = message
        super().__init__(self.message)


def roi_error_fallback(
    error_type,
    error_message,
    stage,
    results_dir,
    filename,
    image_num,
    eval_subset_filenames,
    *,
    num_keypoints=None,
    avg_num_of_matches_per_dst_keypoint=None,
    feature_match_fig=None,
    transformed_image=None,
    transform_model=None,
    valid_homography_flag=None,
    edges_image=None,
    num_lines_total=None,
    lines_image=None,
    num_lines_in_tube_mask=None,
    num_vert_lines=None,
    vert_lines_fig=None,
    num_hor_lines=None,
    hor_lines_fig=None,
    final_roi_on_image=None,
    inverse_transformed_mask=None,
    jaccard=None,
    dice=None,
    eval_mode=True,
):
    """Write eval metric file with available stats, and assign None to remaining eval stages that cannot be reached"""

    if error_type == "Error":
        if stage == 1:
            save_roi_stage_1_results(
                results_dir,
                filename,
                image_num,
                eval_subset_filenames,
                num_keypoints,
                avg_num_of_matches_per_dst_keypoint,
                feature_match_fig,
                transformed_image,
                transformed_image_copy=None,
                transform_model=transform_model,
                valid_homography_flag=valid_homography_flag,
            )

            if eval_mode == True:
                pass

                # TODO - Fallback to ground truth label as ROI
        elif stage == 2:
            save_roi_stage_2_results(
                results_dir,
                filename,
                image_num,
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
            if eval_mode == True:
                pass
                # TODO - Fallback to ground truth label as ROI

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


def save_roi_stage_1_results(
    results_dir,
    filename,
    image_num,
    eval_subset_filenames,
    num_keypoints=None,
    avg_num_of_matches_per_dst_keypoint=None,
    feature_match_fig=None,
    transformed_image=None,
    transformed_image_copy=None,
    transform_model=None,
    valid_homography_flag=None,
):
    """Any None values indicate a failure before/at this pipeline stage"""
    # Save eval metrics and images to results dir for this image

    eval_metrics_df = pd.DataFrame(
        [
            {
                "num_keypoints": num_keypoints,
                "avg_num_of_matches_per_target_keypoint": avg_num_of_matches_per_dst_keypoint,
                "valid_homography_flag": valid_homography_flag,
            }
        ]
    )
    eval_metrics_df.to_csv(
        f"{results_dir}/intermediate_results/eval_results_stage1_{filename}.csv",
        index=False,
    )

    # Save ONLY subset images to results dir
    print(eval_subset_filenames)
    if filename in eval_subset_filenames:
        if feature_match_fig is not None:
            feature_match_fig.savefig(f"{results_dir}/feature_matches/{filename}")

        if transformed_image_copy is not None:
            success = imwrite(
                f"{results_dir}/tube_in_box/{filename}", transformed_image_copy
            )
            if success == 0:
                print(f"Error saving tube in box image for {filename}")

    # Save all transformed images to results/transformed_images with filenames in number order
    if transformed_image is not None:
        success = imwrite(
            f"{results_dir}/transformed_images/image_{image_num}.jpg",
            transformed_image,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")

    # Save all transform models to results/transform_model_objects with filenames in number order
    if transform_model is not None:
        try:
            with open(
                f"{results_dir}/transform_model_objects/image_{image_num}.pkl",
                "wb",
            ) as file:
                # Use pickle.dump to serialize the object and write to the file
                pickle.dump(transform_model, file)
            print(f"Object successfully saved to {filename}")
        except Exception as e:
            print(f"Error saving object: {e}")


def save_roi_stage_2_results(
    results_dir,
    filename,
    image_num,
    eval_subset_filenames,
    edges_image=None,
    num_lines_total=None,
    lines_image=None,
    num_lines_in_tube_mask=None,
    num_vert_lines=None,
    vert_lines_fig=None,
    num_hor_lines=None,
    hor_lines_fig=None,
    final_roi_on_image=None,
    inverse_transformed_mask=None,
    jaccard=None,
    dice=None,
):
    """Any None values indicate a failure before/at this pipeline stage"""

    # Save eval metrics and images to results dir for this image
    eval_metrics_df = pd.DataFrame(
        [
            {
                "num_hough_lines_total": num_lines_total,
                "num_hough_lines_in_region": num_lines_in_tube_mask,
                "num_valid_pairs_vertical": num_vert_lines,
                "num_valid_pairs_horizontal": num_hor_lines,
                "IoU": jaccard,
                "Dice": dice,
            }
        ]
    )

    eval_metrics_df.to_csv(
        f"{results_dir}/intermediate_results/eval_results_stage2_{filename}.csv",
        index=False,
    )

    # Extra eval - save all bounding box lines images for analysis

    # All hough lines in test tube

    if lines_image is not None:
        success = imwrite(f"{results_dir}/hough_lines/{filename}", lines_image)
        if success == 0:
            print(f"Error saving hough line image for {filename}")

    if vert_lines_fig is not None:
        vert_lines_fig.savefig(f"{results_dir}/valid_vertical_hough_lines/{filename}")

    if hor_lines_fig is not None:
        hor_lines_fig.savefig(f"{results_dir}/valid_horizontal_hough_lines/{filename}")

    # Save ONLY subset images to results dir
    if filename in eval_subset_filenames:
        if edges_image is not None:
            success = imwrite(f"{results_dir}/edge_detection/{filename}", edges_image)
            if success == 0:
                print(f"Error saving edges image for {filename}")

        if lines_image is not None:
            success = imwrite(f"{results_dir}/hough_lines/{filename}", lines_image)
            if success == 0:
                print(f"Error saving hough line image for {filename}")

        if vert_lines_fig is not None:
            vert_lines_fig.savefig(
                f"{results_dir}/valid_vertical_hough_lines/{filename}"
            )

        if hor_lines_fig is not None:
            hor_lines_fig.savefig(
                f"{results_dir}/valid_horizontal_hough_lines/{filename}"
            )

        if final_roi_on_image is not None:
            success = imwrite(f"{results_dir}/final_roi/{filename}", final_roi_on_image)
            if success == 0:
                print(f"Error saving final ROI image for {filename}")

    # Save all masks to roi_masks directory for donwstream use
    if inverse_transformed_mask is not None:
        success = imwrite(
            f"{results_dir}/roi_masks/image_{image_num}.jpg",
            inverse_transformed_mask,
        )
        if success == 0:
            print(f"Error saving image_{image_num}.jpg")
