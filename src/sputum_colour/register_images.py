import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import ORB, match_descriptors, plot_matched_features
from skimage.measure import ransac
from skimage.transform import AffineTransform, ProjectiveTransform, warp
from skimage import util
from skimage.util import img_as_ubyte
from skimage.morphology import dilation, closing

from sputum_colour import roi_logging
from sputum_colour.performance import monitored


@monitored
def detect_features(
    descriptor_type,
    image,
    orb_fast_n,
    orb_fast_threshold,
    orb_harris_k,
):

    warning = False

    if descriptor_type == "ORB":
        orb_params = {
            name: value
            for name, value in {
                "fast_n": orb_fast_n,
                "fast_threshold": orb_fast_threshold,
                "harris_k": orb_harris_k,
            }.items()
            if value is not None
        }

        # Detect features and descriptors - reduce fast_threshold if none found
        for tries in range(4):
            try:
                orb = ORB(n_keypoints=250, **orb_params)
                orb.detect_and_extract(image)
                break  # TODO check
            except RuntimeError:
                orb_params["fast_threshold"] -= 0.01

        keypoints = orb.keypoints
        descriptors = orb.descriptors

        if type(keypoints) is not np.ndarray:  # None
            warning = True

    elif descriptor_type == "SIFT" or descriptor_type == "SURF":
        raise roi_logging.ROIPipelineError(
            "Feature detection only supported for ORB descriptors."
        )

    return descriptors, keypoints, warning


def remove_clumps(keypoints, descriptors, dist, num_close):
    not_valid_indices = set()
    for index, keypoint in enumerate(keypoints):
        distances = np.linalg.norm(keypoints - keypoint, axis=1)
        if np.count_nonzero(distances < dist) >= num_close:
            not_valid_indices.add(index)

    valid_indices = np.array(
        [index for index in range(len(keypoints)) if index not in not_valid_indices],
        dtype=int,
    )
    valid_keypoints = keypoints[valid_indices]
    valid_descriptors = descriptors[valid_indices]

    return valid_keypoints, valid_descriptors


@monitored
def match_features(src_descriptors, dst_descriptors, src_keypoints, dst_keypoints):
    matches = match_descriptors(
        src_descriptors, dst_descriptors, max_distance=128, cross_check=True
    )
    src_matches = src_keypoints[matches[:, 0]]  # acc keypoint coords
    dst_matches = dst_keypoints[matches[:, 1]]
    avg_num_of_matches_per_dst_keypoint = (
        len(matches) / len(dst_keypoints) if len(dst_keypoints) else 0.0
    )

    # print("num target keypoints in matches: ", len(dst_keypoints))
    # print("num src keypoints in matches: ", len(src_keypoints))
    # print("num matches: ", len(matches))

    return src_matches, dst_matches, matches, avg_num_of_matches_per_dst_keypoint


def _estimate_missing_keypoint(
    valid_src_keypoints,
    missing_row,
    missing_col,
    ranges_y,
    ranges_x,
    split_y,
    split_x,
):
    warnings_list = []
    # Use ONLY valid ransac KPs to estimate position of missing marker for correct cell
    vertical_neighbor_columns = []
    for neighbor_row in (missing_row - 1, missing_row + 1):
        if 0 <= neighbor_row < split_y:
            neighbor_y0, neighbor_y1 = ranges_y[neighbor_row]
            neighbor_x0, neighbor_x1 = ranges_x[missing_col]
            in_neighbor = (
                (valid_src_keypoints[:, 0] >= neighbor_y0)
                & (valid_src_keypoints[:, 0] < neighbor_y1)
                & (valid_src_keypoints[:, 1] >= neighbor_x0)
                & (valid_src_keypoints[:, 1] < neighbor_x1)
            )
            if np.any(in_neighbor):
                vertical_neighbor_columns.append(
                    np.mean(valid_src_keypoints[in_neighbor, 1])
                )

    horizontal_neighbor_rows = []
    for neighbor_col in (missing_col - 1, missing_col + 1):
        if 0 <= neighbor_col < split_x:
            neighbor_y0, neighbor_y1 = ranges_y[missing_row]
            neighbor_x0, neighbor_x1 = ranges_x[neighbor_col]
            in_neighbor = (
                (valid_src_keypoints[:, 0] >= neighbor_y0)
                & (valid_src_keypoints[:, 0] < neighbor_y1)
                & (valid_src_keypoints[:, 1] >= neighbor_x0)
                & (valid_src_keypoints[:, 1] < neighbor_x1)
            )
            if np.any(in_neighbor):
                horizontal_neighbor_rows.append(
                    np.mean(valid_src_keypoints[in_neighbor, 0])
                )

    if not vertical_neighbor_columns or not horizontal_neighbor_rows:
        warnings_list.append(
            (
                "Error",
                "Cannot infer the missing source feature: RANSAC inliers are missing from adjacent clumps",
            )
        )
        return (None, None, None, None, None, None, warnings_list)

    # Assign estimated marker position as a pseudo_keypoint
    estimated_col = np.mean(vertical_neighbor_columns)
    estimated_row = np.mean(horizontal_neighbor_rows)
    return np.array(
        [[estimated_row, estimated_col]], dtype=valid_src_keypoints.dtype
    ), warnings_list


@monitored
def check_feature_matches(src_image, dst_image, matches, src_keypoints, dst_keypoints):

    # Plot keypoints and matches
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    plt.gray()
    plot_matched_features(
        src_image,
        dst_image,
        keypoints0=src_keypoints,
        keypoints1=dst_keypoints,
        matches=matches,
        ax=ax,
    )
    ax.set_title("Keypoint Matches")
    plt.close(fig)
    # plt.show()

    return fig


@monitored
def compute_transformation(src_matches, dst_matches, seed):
    warnings_list = []
    inlier_votes = np.zeros(len(src_matches), dtype=np.uint8)
    for ransac_seed in (seed, seed + 5, seed + 10, seed + 15, seed + 20):
        _, inliers = ransac(
            (src_matches, dst_matches),
            ProjectiveTransform,
            min_samples=4,
            residual_threshold=20,
            max_trials=2000,
            rng=ransac_seed,
        )
        if inliers is None or len(inliers) != len(src_matches):
            warnings_list.append(
                (
                    "Error",
                    f"RANSAC with seed {ransac_seed} did not return a valid inlier mask",
                )
            )
            return None, None, None, warnings_list

        inlier_votes += np.asarray(inliers, dtype=np.uint8)

    inliers = inlier_votes >= 2
    inlier_src_matches = src_matches[inliers]
    inlier_dst_matches = dst_matches[inliers]
    if len(inlier_src_matches) < 4:
        warnings_list.append(
            (
                "Error",
                "At least four correspondences must be inliers in 2 or more RANSAC runs to estimate a homography",
            )
        )
        return None, None, None, warnings_list

    inlier_indices = np.flatnonzero(inliers)
    inlier_matches = np.column_stack((inlier_indices, inlier_indices))

    cv_src_inliers = inlier_src_matches[:, [1, 0]].astype(np.float32)
    cv_dst_inliers = inlier_dst_matches[:, [1, 0]].astype(np.float32)

    Hmatrix, mask = cv2.findHomography(cv_src_inliers, cv_dst_inliers, method=0)
    if Hmatrix is None:
        warnings_list.append(
            ("Error", "Could not estimate a homography from consensus inliers")
        )
        return None, None, None, warnings_list

    return Hmatrix, inliers, inlier_matches, warnings_list


@monitored
def transform_image(transform_matrix, image1, image2):

    # Warp source image into destination image coordinates
    warped = cv2.warpPerspective(
        image1,
        transform_matrix,
        (image2.shape[1], image2.shape[0]),
        borderMode=cv2.BORDER_REPLICATE,
    )

    # new_image = img_as_ubyte(warped)

    return warped


###################
# MAIN FUNCTIONS
##################


@monitored
def pre_process_image(image):

    closed = closing(image)
    blurred = cv2.GaussianBlur(closed, (11, 11), 0)
    blurred = cv2.GaussianBlur(blurred, (11, 11), 0)
    blurred = cv2.GaussianBlur(blurred, (11, 11), 0)
    blurred = cv2.GaussianBlur(blurred, (11, 11), 0)

    return blurred


@monitored
def feature_match(
    src_image,
    dst_image,
    crop,
    descriptor_type,
    orb_fast_n,
    orb_fast_threshold,
    orb_harris_k,
    filter_out_clumps,
    clump_dist,
    clump_num_close,
    feature_location_constraint,
    seed=16,
):

    warnings_list = []

    if crop != None:
        cropped_dst_image = util.crop(dst_image, crop)

    if feature_location_constraint == None:
        raise roi_logging.ROIPipelineError(
            "Feature matching not supported without feature_location_constraint set to (2,2)."
        )

        src_descriptors, src_keypoints = detect_features(
            descriptor_type,
            src_image,
            orb_fast_n,
            orb_fast_threshold,
            orb_harris_k,
        )
        dst_descriptors, dst_keypoints = detect_features(
            descriptor_type,
            cropped_dst_image,
            orb_fast_n,
            orb_fast_threshold,
            orb_harris_k,
        )

        if filter_out_clumps:
            src_keypoints_valid, src_descriptors_valid = remove_clumps(
                src_keypoints, src_descriptors, clump_dist, clump_num_close
            )
            dst_keypoints_valid, dst_descriptors_valid = remove_clumps(
                dst_keypoints, dst_descriptors, clump_dist, clump_num_close
            )
        else:
            src_keypoints_valid = src_keypoints
            src_descriptors_valid = src_descriptors
            dst_keypoints_valid = dst_keypoints
            dst_descriptors_valid = dst_descriptors

        # Shift the values of keypoints by the amount taken off the starting axes
        # so that the pixel position aligns with the original image (from before cropping)
        shifted_dst_keypoints_valid = dst_keypoints_valid + [crop[0][0], crop[1][0]]

        src_matches, dst_matches, matches, avg_num_of_matches_per_dst_keypoint = (
            match_features(
                src_descriptors_valid,
                dst_descriptors_valid,
                src_keypoints_valid,
                shifted_dst_keypoints_valid,
            )
        )

    else:
        if feature_location_constraint != (2, 2):
            raise roi_logging.ROIPipelineError(
                "Feature matching not supported without feature_location_constraint set to (2,2)."
            )

        # feature_location_constraint contains (split_x, split_y) where split__ is the number of sections to split each axis of the image into
        split_x = feature_location_constraint[0]
        cell_size_x = src_image.shape[1] / split_x
        ranges_x = []
        for i in range(0, split_x):
            ranges_x.append(
                (i * cell_size_x, (i + 1) * cell_size_x)
            )  # if inclusive:exclusive

        split_y = feature_location_constraint[1]
        cell_size_y = src_image.shape[0] / split_y
        ranges_y = []
        for i in range(0, split_y):
            ranges_y.append(
                (i * cell_size_y, (i + 1) * cell_size_y)
            )  # if inclusive:exclusive

        src_descriptor_clumps = []
        dst_descriptor_clumps = []
        src_keypoint_clumps = []
        dst_keypoint_clumps = []

        for cell_row, (y0, y1) in enumerate(ranges_y):
            for cell_col, (x0, x1) in enumerate(ranges_x):
                src_cell = src_image[int(y0) : int(y1), int(x0) : int(x1)]
                dst_cell = cropped_dst_image[int(y0) : int(y1), int(x0) : int(x1)]

                src_cell_descriptors, src_cell_keypoints, warning = detect_features(
                    descriptor_type,
                    src_cell,
                    orb_fast_n,
                    orb_fast_threshold,
                    orb_harris_k,
                )
                if warning == True:
                    warnings_list.append(
                        (
                            "Warning",
                            f"No ORB keypoints could be identified in cell {cell_row}, {cell_col}",
                        )
                    )

                dst_cell_descriptors, dst_cell_keypoints, warning = detect_features(
                    descriptor_type,
                    dst_cell,
                    orb_fast_n,
                    orb_fast_threshold,
                    orb_harris_k,
                )
                if warning == True:
                    raise roi_logging.ROIPipelineError(
                        f"No ORB keypoints could be identified in cell {cell_row}, {cell_col} for target image!"
                    )

                dst_keypoint_clumps.append(dst_cell_keypoints + [int(y0), int(x0)])
                dst_descriptor_clumps.append(dst_cell_descriptors)
                if type(src_cell_keypoints) is np.ndarray:
                    src_keypoint_clumps.append(src_cell_keypoints + [int(y0), int(x0)])
                    src_descriptor_clumps.append(src_cell_descriptors)

        src_descriptors = np.concatenate(src_descriptor_clumps, axis=0)
        dst_descriptors = np.concatenate(dst_descriptor_clumps, axis=0)
        src_keypoints = np.concatenate(src_keypoint_clumps, axis=0)
        dst_keypoints = np.concatenate(dst_keypoint_clumps, axis=0)

        if filter_out_clumps:
            src_keypoints_valid, src_descriptors_valid = remove_clumps(
                src_keypoints, src_descriptors, clump_dist, clump_num_close
            )
            dst_keypoints_valid, dst_descriptors_valid = remove_clumps(
                dst_keypoints, dst_descriptors, clump_dist, clump_num_close
            )
        else:
            warnings_list.append(
                (
                    "Warning",
                    "Feature matching not recommended without setting filter_out_clumps.",
                )
            )

            src_keypoints_valid = src_keypoints
            src_descriptors_valid = src_descriptors
            dst_keypoints_valid = dst_keypoints
            dst_descriptors_valid = dst_descriptors

        # Check for any cells with no keypoints present
        empty_src_cells = []
        for cell_row, (y0, y1) in enumerate(ranges_y):
            for cell_col, (x0, x1) in enumerate(ranges_x):
                src_indices = np.flatnonzero(
                    (src_keypoints_valid[:, 0] >= y0)
                    & (src_keypoints_valid[:, 0] < y1)
                    & (src_keypoints_valid[:, 1] >= x0)
                    & (src_keypoints_valid[:, 1] < x1)
                )
                if len(src_indices) == 0:
                    empty_src_cells.append((cell_row, cell_col))

        all_matches = []
        all_avgs = []

        # Match features for non-empty cells using descriptor similarity
        for cell_row, (y0, y1) in enumerate(ranges_y):
            for cell_col, (x0, x1) in enumerate(ranges_x):
                # print("new cell")
                if (cell_row, cell_col) in empty_src_cells:
                    # print(cell_row, cell_col, " is empty!")
                    continue

                src_indices = np.flatnonzero(
                    (src_keypoints_valid[:, 0] >= y0)
                    & (src_keypoints_valid[:, 0] < y1)
                    & (src_keypoints_valid[:, 1] >= x0)
                    & (src_keypoints_valid[:, 1] < x1)
                )

                dst_indices = np.flatnonzero(
                    (dst_keypoints_valid[:, 0] >= y0)
                    & (dst_keypoints_valid[:, 0] < y1)
                    & (dst_keypoints_valid[:, 1] >= x0)
                    & (dst_keypoints_valid[:, 1] < x1)
                )

                _, _, clump_matches, avg_num_of_matches_per_dst_keypoint = (
                    match_features(
                        src_descriptors_valid[src_indices],
                        dst_descriptors_valid[dst_indices],
                        src_keypoints_valid[src_indices],
                        dst_keypoints_valid[dst_indices],
                    )
                )

                all_matches.append(
                    np.column_stack(
                        (
                            src_indices[clump_matches[:, 0]],
                            dst_indices[clump_matches[:, 1]],
                        )
                    )
                )
                all_avgs.append(avg_num_of_matches_per_dst_keypoint)

        # Check if exactly one cell with no KPs
        if len(empty_src_cells) == 1:
            missing_row, missing_col = empty_src_cells[0]
            if not all_matches:
                warnings_list.append(
                    (
                        "Error",
                        "Cannot infer the missing source feature: no matches were found in the other clumps",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Combine main matches from all cells
            matches = np.concatenate(all_matches, axis=0)
            matched_src_keypoints = src_keypoints_valid[matches[:, 0]]
            matched_dst_keypoints = dst_keypoints_valid[matches[:, 1]] + [
                crop[0][0],
                crop[1][0],
            ]
            if len(matched_src_keypoints) < 3:
                warnings_list.append(
                    (
                        "Error",
                        "Cannot infer the missing source feature: at least three matches are required for affine RANSAC",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Compute affine ransac with known KPs to estimate which are valid black markers
            _, ransac_inliers = ransac(
                (matched_src_keypoints, matched_dst_keypoints),
                AffineTransform,
                min_samples=3,
                residual_threshold=20,
                max_trials=2000,
                rng=0,
            )
            if ransac_inliers is None or np.count_nonzero(ransac_inliers) < 3:
                warnings_list.append(
                    (
                        "Error",
                        "Cannot infer the missing source feature: affine RANSAC found fewer than three valid matches",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            valid_src_keypoints = matched_src_keypoints[ransac_inliers]
            pseudo_keypoint, warnings_list_new = _estimate_missing_keypoint(
                valid_src_keypoints,
                missing_row,
                missing_col,
                ranges_y,
                ranges_x,
                split_y,
                split_x,
            )
            if len(warnings_list_new) > 0:
                warnings_list.extend(warnings_list_new)
                return (None, None, None, None, None, None, warnings_list)

            # Assign arbitrary other src descriptor value as the descriptor for the pseudo_keypoint
            if len(src_descriptors_valid):
                pseudo_descriptor = src_descriptors_valid[:1]
            elif len(src_descriptors):
                pseudo_descriptor = src_descriptors[:1]
            else:
                warnings_list.append(
                    (
                        "Error",
                        "Cannot create a pseudo-feature because no source descriptors were detected",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Find target image keypoints in corresponding cell
            missing_y0, missing_y1 = ranges_y[missing_row]
            missing_x0, missing_x1 = ranges_x[missing_col]
            dst_indices = np.flatnonzero(
                (dst_keypoints_valid[:, 0] >= missing_y0)
                & (dst_keypoints_valid[:, 0] < missing_y1)
                & (dst_keypoints_valid[:, 1] >= missing_x0)
                & (dst_keypoints_valid[:, 1] < missing_x1)
            )
            if not len(dst_indices):
                warnings_list.append(
                    (
                        "Error",
                        "Cannot match the inferred source feature because the corresponding destination clump has no keypoints",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Re-match the pseudo keypoint to the best target image keypoint
            pseudo_index = len(src_keypoints_valid)
            _, _, pseudo_matches, pseudo_avg = match_features(
                pseudo_descriptor,
                dst_descriptors_valid[dst_indices],
                pseudo_keypoint,
                dst_keypoints_valid[dst_indices],
            )
            if not len(pseudo_matches):
                warnings_list.append(
                    (
                        "Error",
                        "No destination feature matched the inferred source feature",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Update keypoints, descriptors, and matches to include pseudo-keypoint + its match
            src_descriptors_valid = np.concatenate(
                (src_descriptors_valid, pseudo_descriptor), axis=0
            )
            src_keypoints_valid = np.concatenate(
                (src_keypoints_valid, pseudo_keypoint), axis=0
            )
            all_matches.append(
                np.column_stack(
                    (
                        np.full(len(pseudo_matches), pseudo_index, dtype=int),
                        dst_indices[pseudo_matches[:, 1]],
                    )
                )
            )
            all_avgs.append(pseudo_avg)

        elif len(empty_src_cells) > 1:
            warnings_list.append(
                (
                    "Warning",
                    "Multiple cells with no projective ORB features detected (after clump removal)",
                )
            )
            return (None, None, None, None, None, None, warnings_list)

        matches = np.concatenate(all_matches, axis=0)

        src_matches = src_keypoints_valid[matches[:, 0]]
        shifted_dst_keypoints_valid = dst_keypoints_valid + [crop[0][0], crop[1][0]]
        dst_matches = shifted_dst_keypoints_valid[matches[:, 1]]

        avg_num_of_matches_per_dst_keypoint = sum(all_avgs) / len(all_avgs)

    # Compute ProjectiveTransform using inliers
    transform_matrix, inliers, inlier_matches, warnings_list_new = (
        compute_transformation(src_matches, dst_matches, seed)
    )

    if len(warnings_list_new) > 0:
        # All possible warnings that come from compute_transformation are actually errors, so fallback to error case
        warnings_list.extend(warnings_list_new)
        return (None, None, None, None, None, None, warnings_list)

    # print("First projective transform before checking for need of a pseudo-kp")
    # check_feature_matches(
    # src_image, dst_image, inlier_matches, src_matches, dst_matches
    # )

    if feature_location_constraint is not None:
        split_x, split_y = feature_location_constraint
        empty_projective_cells = []
        for cell_row, (y0, y1) in enumerate(ranges_y):
            for cell_col, (x0, x1) in enumerate(ranges_x):
                in_cell = (
                    (src_matches[inliers, 0] >= y0)
                    & (src_matches[inliers, 0] < y1)
                    & (src_matches[inliers, 1] >= x0)
                    & (src_matches[inliers, 1] < x1)
                )
                if not np.any(in_cell):
                    empty_projective_cells.append((cell_row, cell_col))

        # Check here whether any cells with no projective ransac matches
        if len(empty_projective_cells) == 1:
            missing_row, missing_col = empty_projective_cells[0]
            pseudo_keypoint, warnings_list = _estimate_missing_keypoint(
                src_matches[inliers],
                missing_row,
                missing_col,
                ranges_y,
                ranges_x,
                split_y,
                split_x,
            )

            if len(warnings_list_new) > 0:
                warnings_list.extend(warnings_list_new)
                return (None, None, None, None, None, None, warnings_list)

            # print("psuedo-kp added at ", pseudo_keypoint)

            if len(src_descriptors_valid):
                pseudo_descriptor = src_descriptors_valid[:1]
            elif len(src_descriptors):
                pseudo_descriptor = src_descriptors[:1]
            else:
                warnings_list.append(
                    (
                        "Error",
                        "Cannot create a pseudo-feature because no source descriptors were detected",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            missing_y0, missing_y1 = ranges_y[missing_row]
            missing_x0, missing_x1 = ranges_x[missing_col]
            dst_indices = np.flatnonzero(
                (dst_keypoints_valid[:, 0] >= missing_y0)
                & (dst_keypoints_valid[:, 0] < missing_y1)
                & (dst_keypoints_valid[:, 1] >= missing_x0)
                & (dst_keypoints_valid[:, 1] < missing_x1)
            )
            if not len(dst_indices):
                warnings_list.append(
                    (
                        "Error",
                        "Cannot match the inferred source feature because the corresponding destination clump has no keypoints",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            # Re-match the pseudo keypoint to the best target image keypoint
            _, _, pseudo_matches, pseudo_avg = match_features(
                pseudo_descriptor,
                dst_descriptors_valid[dst_indices],
                pseudo_keypoint,
                dst_keypoints_valid[dst_indices],
            )
            if not len(pseudo_matches):
                warnings_list.append(
                    (
                        "Error",
                        "No destination feature matched the inferred source feature",
                    )
                )
                return (None, None, None, None, None, None, warnings_list)

            else:
                pass
                # print("Pseudo-kp successfully matched by descriptor")

            # print("Any by desc match after adding pseudo-kp?:")
            # check_feature_matches(
            # src_image,
            # dst_image,
            # pseudo_matches,
            # pseudo_keypoint,
            # dst_keypoints_valid[dst_indices],
            # )

            pseudo_index = len(src_keypoints_valid)
            src_descriptors_valid = np.concatenate(
                (src_descriptors_valid, pseudo_descriptor), axis=0
            )
            src_keypoints_valid = np.concatenate(
                (src_keypoints_valid, pseudo_keypoint), axis=0
            )
            matches = np.concatenate(
                (
                    matches,
                    np.column_stack(
                        (
                            np.full(len(pseudo_matches), pseudo_index, dtype=int),
                            dst_indices[pseudo_matches[:, 1]],
                        )
                    ),
                ),
                axis=0,
            )
            src_matches = src_keypoints_valid[matches[:, 0]]
            dst_matches = shifted_dst_keypoints_valid[matches[:, 1]]

            if all_avgs:
                all_avgs.append(pseudo_avg)
                avg_num_of_matches_per_dst_keypoint = sum(all_avgs) / len(all_avgs)

            transform_matrix, inliers, inlier_matches, warnings_list_new = (
                compute_transformation(src_matches, dst_matches, seed)
            )

            if len(warnings_list_new) > 0:
                # All possible warnings that come from compute_transformation are actually errors, so fallback to error case
                warnings_list.extend(warnings_list_new)
                return (None, None, None, None, None, None, warnings_list)

        elif len(empty_projective_cells) > 1:
            warnings_list.append(
                ("Warning", "Multiple cells with no projective RANSAC matches")
            )
            return (None, None, None, None, None, None, warnings_list)

    # print("The original matches: ")
    # check_feature_matches(
    #    src_image, dst_image, matches, src_keypoints_valid, shifted_dst_keypoints_valid
    # )

    # print("Final projective transform matches")
    fig = check_feature_matches(
        src_image, dst_image, inlier_matches, src_matches, dst_matches
    )

    return (
        src_matches,
        dst_matches,
        len(src_keypoints_valid),
        avg_num_of_matches_per_dst_keypoint,
        fig,
        transform_matrix,
        warnings_list,
    )


def check_projective_denominator(H, image_shape):

    h, w = image_shape[:2]

    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])

    denominator = corners @ H[2, :]

    # print("Corner denominators:", denominator)

    crosses_infinity = denominator.min() <= 0 <= denominator.max()

    # print("Crosses line at infinity:", crosses_infinity)

    return denominator


def check_transformed_corners(H, image_shape):

    h, w = image_shape[:2]

    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)

    transformed = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

    return transformed


def check_image_coverage(H, image_shape):

    h, w = image_shape[:2]

    # Create a mask covering the source image
    source_mask = np.ones((h, w), dtype=np.uint8)

    # Transform the mask
    warped_mask = cv2.warpPerspective(source_mask, H, (w, h))

    coverage = np.count_nonzero(warped_mask) / (w * h)

    if coverage <= 0.73:
        return False

    return True


def validate_homography(H, image_shape):
    """Check H matrix against 6 defined potentially problematic homography properties. All raise a warning, except the projective denominator check, which raises an error."""

    h, w = image_shape[:2]
    warnings_list = []

    # 1. Matrix validity - Warning
    if not np.all(np.isfinite(H)):
        warnings_list.append(("Warning", "Failed matrix validity"))

    if abs(np.linalg.det(H)) < 1e-12:
        warnings_list.append(("Warning", "Failed matrix validity"))

    # 2. Projective denominator - ERROR
    denominators = check_projective_denominator(H, image_shape)
    if denominators.min() <= 0 <= denominators.max():
        warnings_list.append(("Error", "Failed projective denominator"))
        return False, warnings_list

    # 3. Transformed corners
    corners = check_transformed_corners(H, image_shape)
    if not np.all(np.isfinite(corners)):
        warnings_list.append(("Warning", "Failed transformed corners"))

    # 4. Convexity
    contour = corners.astype(np.float32)
    if not cv2.isContourConvex(contour):
        warnings_list.append(("Warning", "Failed convexity"))

    # 5. Area ratio
    area = cv2.contourArea(contour)
    area_ratio = area / (w * h)
    if area_ratio < 0.1 or area_ratio > 10:
        warnings_list.append(("Warning", "Failed area ratio"))

    # 6. Black area check
    if check_image_coverage(H, image_shape) == False:
        warnings_list.append(("Warning", "Failed black area check"))

    return True, warnings_list


@monitored
def transform(transform_matrix, src_image, dst_image):
    """Transforms the COLOUR image using the defined projective transform model"""
    transformed_image = transform_image(transform_matrix, src_image, dst_image)

    # fig, ax = plt.subplots()
    # ax.imshow(transformed_image)
    # ax.set_title("Registered Image")

    # fig, ax = plt.subplots()
    # ax.imshow(cv2.cvtColor(dst_image, cv2.COLOR_BGR2RGB))
    # ax.set_title("Target Reference Image")

    return transformed_image, transform_matrix
