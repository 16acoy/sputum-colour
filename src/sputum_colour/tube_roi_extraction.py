import matplotlib.pyplot as plt
from sputum_colour import data_loading, roi_logging
import cv2
from skimage.util import img_as_ubyte
from sklearn.metrics import jaccard_score
import numpy as np
from skimage import draw
import itertools
import pickle
from skimage.transform import warp

from sputum_colour.performance import monitored


@monitored
def get_oriented_lines(lines_in_tube_mask, orientation_tolerance_angles):
    vertical_lines = []
    horizontal_lines = []
    for line_num in range(len(lines_in_tube_mask)):
        line = lines_in_tube_mask[line_num]
        # Get start and end pixel of line
        x1, y1, x2, y2 = line.tolist()
        # Get all pixels on the line
        row_pixel_list, col_pixel_list = draw.line(y1, x1, y2, x2)
        """
        img = np.zeros((4032, 3024), dtype=np.uint8)
        img[row_pixel_list, col_pixel_list] = 1
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        ax[0].imshow(img, cmap='gray')
        ax[0].set_title('One line')
        plt.tight_layout()
        plt.show()
        """

        # Get angle of line
        angle_rads = np.arctan2(y2 - y1, x2 - x1)
        angle = np.degrees(angle_rads)
        if angle < 0:
            angle += 180

        # Filter what is considered v/h based on orientation_tolerance_angles parameter

        if (
            angle >= orientation_tolerance_angles[0][0]
            and angle <= orientation_tolerance_angles[0][1]
        ):
            vertical_lines.append((row_pixel_list, col_pixel_list))
        elif (angle >= 0 and angle <= orientation_tolerance_angles[1][1]) or (
            angle >= orientation_tolerance_angles[1][0] and angle <= 180
        ):
            horizontal_lines.append((row_pixel_list, col_pixel_list))

    return vertical_lines, horizontal_lines


def _get_line_coordinate_profile(line, dist_coord, fixed_coord):
    """For ONE vertical/horizontal line, get the average (x/y) coordinate for a given (y/x) POINT, by a scanning-based method. Accounts for lines having thickness."""
    # Store distance-coordinate values grouped by their fixed-coordinate value.
    coord_values = {}

    # Iterate over the x and y coordinates of each point in the line (ordered depending on line orientation type)
    for fixed_value, dist_value in zip(line[fixed_coord], line[dist_coord]):
        # Add the distance value to the list for this fixed-coordinate value.
        coord_values.setdefault(fixed_value, []).append(dist_value)

    # Calculate the mean distance-coordinate value for each fixed-coordinate group.
    return {
        fixed_value: sum(values) / len(values)
        for fixed_value, values in coord_values.items()
    }


def _get_pair_distance_and_midpoint(profile1, profile2):
    """Get the average distance + midpoint between TWO lines, using pre-computed scanning-based average x/y coords for each line."""
    start1 = min(profile1)
    start2 = min(profile2)
    span1 = max(profile1) - start1
    span2 = max(profile2) - start2
    total_dist = 0
    total_midpoint = 0
    count = 0

    for offset in range(max(span1, span2)):
        coord_value1 = profile1.get(start1 + offset)
        coord_value2 = profile2.get(start2 + offset)
        if coord_value1 is None:
            continue  # Ignore this row/column as only 0/1 line has a pixel here
        if coord_value2 is None:
            continue  # Ignore this row/column as only 0/1 line has a pixel here

        lines_distance = abs(coord_value1 - coord_value2)
        total_dist += lines_distance
        lines_midpoint = min(coord_value1, coord_value2) + lines_distance / 2
        total_midpoint += lines_midpoint
        count += 1

    return total_dist / count, total_midpoint / count


# Calculate average distance between all lines
@monitored
def get_average_distance(
    line_type, lines
):  # lines = list of [y_coords, x_coords] (or their keys if need dict of atributes)
    if line_type == "vertical":
        dist_coord = 1  # x
        fixed_coord = 0  # y
    elif line_type == "horizontal":
        dist_coord = 0  # y
        fixed_coord = 1  # x

    # Need to calculate horizontal distance

    profiles = [
        _get_line_coordinate_profile(line, dist_coord, fixed_coord) for line in lines
    ]
    pair_distances = {}
    pair_midpoints = {}
    for key1, profile1 in enumerate(profiles):
        for key2 in range(key1 + 1, len(profiles)):
            pair_distances[(key1, key2)], pair_midpoints[(key1, key2)] = (
                _get_pair_distance_and_midpoint(profile1, profiles[key2])
            )

    return pair_distances, pair_midpoints


@monitored
def get_valid_line_pairs(pair_distances, t_low, t_high):

    # If average distance between any pair is = known pixels, add to valid lines

    pairs_valid = {
        k: v for k, v in pair_distances.items() if v >= t_low and v <= t_high
    }
    # print("Num valid pairs: ", len(pairs_valid))
    # print("distances:", pairs_valid.items())
    key_pairs_valid = [k for k, v in pairs_valid.items()]  # tuples of valid keys
    # print(key_pairs_valid)

    return key_pairs_valid


def _get_valid_line_pairs_in_edge_batches(
    lines,
    line_type,
    t_low,
    t_high,
    batch_size,
    print_batches=False,
    stop_condition=None,
    search_from_one_end=False,
):

    warnings_list = []

    # Store valid line-pair index combinations found during the search.
    key_pairs_valid = []

    # Store the midpoint and distance calculated for each line pair,
    # using the pair of line indices as the dictionary key.
    pair_midpoints = {}
    pair_distances = {}

    # Split each batch approximately equally between the two ends
    # of the remaining search range.
    half_batch_size = batch_size // 2

    # Define the current search boundaries.
    left = 0
    right = len(lines)

    # Track the number of batches processed.
    batch_num = 0

    # Keep track of all line indices examined so far.
    # This allows new lines to be compared with previously examined lines.
    examined_indices = []

    # Determine which coordinate represents distance along a line
    # and which coordinate remains fixed, based on the line orientation.
    dist_coord = (
        1 if line_type == "vertical" else 0
    )  # Examine the x distances for vert line pairs, and y distances for hor line pairs
    fixed_coord = 0 if line_type == "vertical" else 1

    # Pre-compute the scanning-based average x/y coords for each individual line (depending on orientation)
    line_profiles = [
        _get_line_coordinate_profile(line, dist_coord, fixed_coord) for line in lines
    ]

    # Continue searching while there are unexamined lines
    # within the current search boundaries.
    some_hor_lines_found = False
    while left < right:
        # Select indices from the left-hand side of the remaining range.
        # The min() prevents the batch from extending beyond the boundary.
        left_indices = list(range(left, min(left + half_batch_size, right)))

        if search_from_one_end:
            # Search only from the left end of the range.
            # No additional indices are selected from the right.
            right_start = right
            batch_indices = left_indices

        else:
            # Select indices from the right-hand side as well.
            # Avoid overlapping with the indices already selected
            # from the left in this batch.
            right_start = max(
                left + len(left_indices),
                right - half_batch_size,
            )

            # Add right-hand indices in reverse order,
            # moving inward from the right boundary.
            batch_indices = left_indices + list(range(right - 1, right_start - 1, -1))

        # Record how many indices had already been examined
        # before adding the current batch.
        previous_count = len(examined_indices)

        # Add the newly selected indices to the search history.
        examined_indices.extend(batch_indices)

        # Optionally display the current batch number for debugging
        # or monitoring the progress of the search.
        # if print_batches:
        # print("batch", batch_num)

        # Store the line pairs generated during this batch.
        new_pair_keys = []

        # Iterate over only the newly added indices.
        # Each new line is paired with every previously examined line,
        # including other new lines from the current batch.
        for new_position in range(previous_count, len(examined_indices)):
            for previous_position in range(new_position):
                # Create a unique key identifying the two lines
                # by their original indices in the input list.
                pair_key = (
                    examined_indices[previous_position],
                    examined_indices[new_position],
                )

                # Calculate the distance and midpoint between the
                # two lines using their precomputed coordinate profiles.
                pair_distances[pair_key], pair_midpoints[pair_key] = (
                    _get_pair_distance_and_midpoint(
                        line_profiles[pair_key[0]],
                        line_profiles[pair_key[1]],
                    )
                )

                # Record this pair so that only newly calculated
                # distances need to be checked for validity.
                new_pair_keys.append(pair_key)

        # Create a dictionary containing only the distances
        # calculated during the current batch.
        new_pair_distances = {
            pair_key: pair_distances[pair_key] for pair_key in new_pair_keys
        }

        # Filter the newly generated line pairs using the specified
        # lower and upper distance thresholds.
        new_key_pairs_valid = get_valid_line_pairs(new_pair_distances, t_low, t_high)

        # If valid pairs have been found, add them to the results.
        if new_key_pairs_valid:
            some_hor_lines_found = True
            key_pairs_valid.extend(new_key_pairs_valid)

            # Check whether the search should stop.
            # If no stopping condition was provided, continue searching.
            # Otherwise, stop when the condition returns True.
            if stop_condition is None or stop_condition(
                key_pairs_valid, new_key_pairs_valid
            ):
                break

        # Move the left boundary past the indices examined
        # from the left side of the current batch.
        left += len(left_indices)

        # Update the right boundary to exclude the indices
        # examined from the right side of the current batch.
        right = right_start

        # Increment the batch counter before the next iteration.
        batch_num += 1

    # Return all valid line-pair keys and the dictionary of
    # calculated midpoints. The distances are used internally
    # for filtering but are not included in the return value.

    if line_type == "horizontal" and len(key_pairs_valid) == 0:
        warnings_list.append(
            ("Error", "No valid horizontal line PAIRS found at expected distance")
        )

    return key_pairs_valid, pair_midpoints, warnings_list


@monitored
def plot_valid_lines(image, lines, key_pairs_valid):

    if key_pairs_valid is not None:
        key_lines_valid = set(itertools.chain(*key_pairs_valid))  # list of valid keys
        # print(key_lines_valid)
        lines_valid = [lines[i] for i in key_lines_valid]  # list of valid lines
    else:
        lines_valid = lines

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))

    output_img = image.copy()

    for lineeee in lines_valid:
        rr, cc = lineeee

        # OpenCV uses (x, y) = (column, row)
        points = list(zip(cc, rr))

        if len(points) >= 2:
            pts = np.array(points, dtype=np.int32)
            cv2.polylines(
                output_img,
                [pts],
                isClosed=False,
                color=(0, 0, 255),  # Red in BGR
                thickness=2,
            )

    ax[0].imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
    ax[0].set_title("Valid lines (v or h)")

    img = np.zeros((4032, 3024), dtype=np.uint8)
    for lineeee in lines_valid:
        (rr, cc) = lineeee
        img[rr, cc] = 1

    ax[1].imshow(img, cmap="gray")
    ax[1].set_title("Valid lines (v or h)")

    plt.tight_layout()
    plt.show()

    return fig


def _get_line_extents(lines):
    return [(min(line[0]), max(line[0]), min(line[1]), max(line[1])) for line in lines]


def _get_valid_tube_boxes_from_extents(
    x_key_pairs_valid,
    y_key_pairs_valid,
    vertical_extents,
    horizontal_extents,
):
    line_segment_tolerance = 10
    valid_boxes = []
    for vert_line_1_key, vert_line_2_key in x_key_pairs_valid:
        vert_line_1 = vertical_extents[vert_line_1_key]
        vert_line_2 = vertical_extents[vert_line_2_key]
        for hor_line_1_key, hor_line_2_key in y_key_pairs_valid:
            hor_line_1 = horizontal_extents[hor_line_1_key]
            hor_line_2 = horizontal_extents[hor_line_2_key]

            # line format is (row_pixel_list (y vals), col_pixel_list (x vals))

            # Check if lowest x value of either line in hor pair is not less than lowest x val of vert line pair
            lowest_x_hor = min(hor_line_1[2], hor_line_2[2])
            lowest_x_vert = min(vert_line_1[2], vert_line_2[2])
            if lowest_x_hor < lowest_x_vert - line_segment_tolerance:
                # Invalid bbox
                continue

            # AND highest x value of either line in hor pair is not more than highest x val of vert line pair
            highest_x_hor = max(hor_line_1[3], hor_line_2[3])
            highest_x_vert = max(vert_line_1[3], vert_line_2[3])
            if highest_x_hor > highest_x_vert + line_segment_tolerance:
                # Invalid bbox
                continue

            # Then highest y val of either line in vert pair is not more than highest y val of hor line pair
            highest_y_vert = max(vert_line_1[1], vert_line_2[1])
            highest_y_hor = max(hor_line_1[1], hor_line_2[1])
            if highest_y_vert > highest_y_hor + line_segment_tolerance:
                # Invalid bbox
                continue

            # AND lowest y val of either line in vert pair is not less than lowest y val of hor pair
            lowest_y_vert = min(vert_line_1[0], vert_line_2[0])
            lowest_y_hor = min(hor_line_1[0], hor_line_2[0])
            if lowest_y_vert < lowest_y_hor - line_segment_tolerance:
                # Invalid bbox
                continue

            valid_boxes.append(
                ((vert_line_1_key, vert_line_2_key), (hor_line_1_key, hor_line_2_key))
            )

    return valid_boxes  # list of ((vert_line_1_key, vert_line_2_key), (hor_line_1_key, hor_line_2_key))


# NOTE - This QC stage was implemented for research but not completed as deemed too difficult to detect
def check_floating_sputum(image, bounding_box_key_pairs, vert_lines, hor_lines):
    ((vert_line_1_key, vert_line_2_key), (hor_line_1_key, hor_line_2_key)) = (
        bounding_box_key_pairs
    )
    vert_line_1 = vert_lines[vert_line_1_key]
    vert_line_2 = vert_lines[vert_line_2_key]
    hor_line_1 = hor_lines[hor_line_1_key]
    hor_line_2 = hor_lines[hor_line_2_key]

    # Get low + high x values of vertical lines
    # Get low + high y vals of hor lines
    # Form rectangle with correct pairs of values, store into x_points array and y_points array
    left_vertical_line = min(
        (vert_line_1, vert_line_2), key=lambda line: np.mean(line[1])
    )
    right_vertical_line = max(
        (vert_line_1, vert_line_2), key=lambda line: np.mean(line[1])
    )
    top_horizontal_line = min(
        (hor_line_1, hor_line_2), key=lambda line: np.mean(line[0])
    )
    bottom_horizontal_line = max(
        (hor_line_1, hor_line_2), key=lambda line: np.mean(line[0])
    )

    x_min = np.max(left_vertical_line[1]) + 30
    x_max = np.min(right_vertical_line[1]) - 30
    y_min = np.max(top_horizontal_line[0]) + 30
    y_max = np.min(bottom_horizontal_line[0]) - 30
    x_points = [x_min, x_max, x_max, x_min]
    y_points = [y_min, y_min, y_max, y_max]

    point_array = data_loading.get_point_array(x_points, y_points).astype(np.int32)

    # Convert polylines to mask using cv2
    h_target, w_target = image.shape[:2]
    mask = np.zeros((h_target, w_target), dtype=np.uint8)
    cv2.fillPoly(mask, [point_array], color=1)

    blurred = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    blurred = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)

    edge_only_image = cv2.Canny(
        blurred,
        threshold1=20,
        threshold2=30,
    )

    fig, ax = plt.subplots()
    ax.imshow(edge_only_image)
    ax.set_title("All edges for floating sputum")
    plt.show()

    lines = cv2.HoughLinesP(
        edge_only_image,
        1.0,
        0.017453292519943295,
        25,
        minLineLength=20,
        maxLineGap=25,
    )

    lines_in_tube_mask = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.tolist()
            # Check if start and end of detected line are within rough target mask for test tube
            if mask[y1][x1] == 1 and mask[y2][x2] == 1:
                lines_in_tube_mask.append(line)

    src_copy = image.copy()
    for line in lines_in_tube_mask:
        x1, y1, x2, y2 = line.tolist()
        cv2.line(src_copy, (x1, y1), (x2, y2), (0, 0, 0), 3)

    fig, ax = plt.subplots()
    if src_copy.ndim == 2:
        ax.imshow(src_copy, cmap="gray")
    else:
        ax.imshow(cv2.cvtColor(src_copy, cv2.COLOR_BGR2RGB))
    ax.set_title("All hough lines for floating sputum")
    plt.show()

    return lines_in_tube_mask


def choose_final_valid_midpoint(key_pairs_valid, lines, pair_midpoints):

    if len(key_pairs_valid) == 0:
        midpoint = None
    else:
        (l1_key, l2_key) = key_pairs_valid[0]
        l1_valid = lines[l1_key]
        l2_valid = lines[l2_key]
        midpoint = pair_midpoints[(l1_key, l2_key)]

    return midpoint


####################
# MAIN FUNCTIONS
#################


@monitored
def get_valid_tube_midpoint(
    image,
    lines_in_tube_mask_vert,
    lines_in_tube_mask_hor,
    orientation_tolerance_angles,
    test_tube_vert_t_low,
    test_tube_vert_t_high,
    test_tube_hor_t_low,
    test_tube_hor_t_high,
    valid_line_filtering_method,
):
    warnings_list = []

    vertical_lines, _ = get_oriented_lines(
        lines_in_tube_mask_vert, orientation_tolerance_angles
    )

    ordered_vertical_lines = sorted(vertical_lines, key=lambda line: line[1][0])

    if len(ordered_vertical_lines) == 0:
        warnings_list.append(
            ("Error", "No vertical hough lines detected in region mask.")
        )
        return (None, None, None, None, None, warnings_list)

    _, horizontal_lines = get_oriented_lines(
        lines_in_tube_mask_hor, orientation_tolerance_angles
    )
    ordered_horizontal_lines = sorted(
        horizontal_lines, key=lambda line: line[0][0], reverse=True
    )

    if len(ordered_horizontal_lines) == 0:
        warnings_list.append(
            ("Error", "No horizontal hough lines detected in region mask.")
        )
        return (None, None, None, None, None, warnings_list)

    print("oriented lines:")
    fig1 = plot_valid_lines(image, ordered_vertical_lines, None)
    fig2 = plot_valid_lines(image, ordered_horizontal_lines, None)

    batch_size = 10
    bounding_box_filtering = valid_line_filtering_method == "bounding_box"
    if bounding_box_filtering:
        vertical_extents = _get_line_extents(ordered_vertical_lines)
        horizontal_extents = _get_line_extents(ordered_horizontal_lines)
    else:
        raise roi_logging.ROIPipelineError(
            "Parameter valid_line_filtering_method should be set to 'bounding_box' for best performance."
        )

    # Batched attempt to find vertical line pairs at the expected pixel distance apart, UNTIL >= 1 found
    x_key_pairs_valid, x_pair_midpoints, _ = _get_valid_line_pairs_in_edge_batches(
        ordered_vertical_lines,
        "vertical",
        test_tube_vert_t_low,
        test_tube_vert_t_high,
        batch_size,
        stop_condition=lambda *_: not bounding_box_filtering,
    )

    # Warnings list returned from _get_valid_line_pairs_in_edge_batches is only relevant for horizontal lines, so instead check manually
    if len(x_key_pairs_valid) == 0:
        warnings_list.append(
            ("Error", "No valid vertical line PAIRS found at expected distance.")
        )
        return (None, None, None, None, None, warnings_list)
    else:
        num_vert_pairs_valid = len(x_key_pairs_valid)

    # Batched attempt to find hor line pairs at expected distance apart,
    # UNTIL >= 1 found that ALSO yields a valid bounding box with some vert pair OR all lines tried
    # NOTE - This returns all the pairs that MAY or MAY NOT yield valid boxes together, and does not indicate WHICH line pair combinations may yield the valid box - this is computed again later
    y_key_pairs_valid, y_pair_midpoints, warnings_list_new = (
        _get_valid_line_pairs_in_edge_batches(
            ordered_horizontal_lines,
            "horizontal",
            test_tube_hor_t_low,
            test_tube_hor_t_high,
            batch_size,
            print_batches=True,
            search_from_one_end=True,
            stop_condition=(
                lambda _, new_horizontal_pairs: bool(
                    _get_valid_tube_boxes_from_extents(
                        x_key_pairs_valid,
                        new_horizontal_pairs,
                        vertical_extents,
                        horizontal_extents,
                    )
                )
            )
            if bounding_box_filtering
            else None,
        )
    )

    # NOTE - If stop condition (bounding box found) never becomes True, the above returns ALL valid DISTANCE pairs accumulated across the entire search.
    # Otherwise it may only contain a batch/SUBSET of all the valid pairs

    # Catch if no horizontal line pairs found (found internally in _get_valid_line_pairs_in_edge_batches)
    if len(warnings_list_new) != 0:  # Equiv to if len(y_key_pairs_valid) == 0:
        warnings_list.extend(warnings_list_new)
        return (None, num_vert_pairs_valid, None, None, None, warnings_list)

    num_hor_pairs_valid = len(y_key_pairs_valid)

    # fig_a = plot_valid_lines(image, ordered_vertical_lines, x_key_pairs_valid)
    # fig_b = plot_valid_lines(image, ordered_horizontal_lines, y_key_pairs_valid)

    # Check for a bounding box, and choose which 2 line pairs to use as our final choice
    if valid_line_filtering_method == "bounding_box":
        # NOW we find WHICH actual line pair combinations yield the valid bounding boxes, and use these
        valid_boxes = _get_valid_tube_boxes_from_extents(
            x_key_pairs_valid,
            y_key_pairs_valid,
            vertical_extents,
            horizontal_extents,
        )

        if len(valid_boxes) == 0:
            warnings_list.append(
                ("Error", "No valid test tube bounding box identified")
            )
            return (
                None,
                num_vert_pairs_valid,
                num_hor_pairs_valid,
                None,
                None,
                warnings_list,
            )
        else:
            # Assign the first valid bounding box as our chosen set of line pairs
            ((vert_line_1_key, vert_line_2_key), (hor_line_1_key, hor_line_2_key)) = (
                valid_boxes[0]
            )

            # NOTE - This QC stage was implemented for research but not completed as deemed too difficult to detect
            # check_floating_sputum(image, ((vert_line_1_key, vert_line_2_key), (hor_line_1_key, hor_line_2_key)), ordered_vertical_lines, ordered_horizontal_lines)

            midpoint_x = choose_final_valid_midpoint(
                [(vert_line_1_key, vert_line_2_key)],
                ordered_vertical_lines,
                x_pair_midpoints,
            )
            midpoint_y = choose_final_valid_midpoint(
                [(hor_line_1_key, hor_line_2_key)],
                ordered_horizontal_lines,
                y_pair_midpoints,
            )
            src_midpoint_pixel = (midpoint_x, midpoint_y)

            fig1 = plot_valid_lines(
                image, ordered_vertical_lines, [(vert_line_1_key, vert_line_2_key)]
            )
            fig2 = plot_valid_lines(
                image, ordered_horizontal_lines, [(hor_line_1_key, hor_line_2_key)]
            )

    elif valid_line_filtering_method == "first":
        raise roi_logging.ROIPipelineError(
            "Parameter valid_line_filtering_method should be set to 'bounding_box' for best performance."
        )
        # Calculate midpoints for estimated ROI
        midpoint_x = choose_final_valid_midpoint(
            x_key_pairs_valid, ordered_vertical_lines, x_pair_midpoints
        )
        midpoint_y = choose_final_valid_midpoint(
            y_key_pairs_valid, ordered_horizontal_lines, y_pair_midpoints
        )
        src_midpoint_pixel = (midpoint_x, midpoint_y)

    return (
        src_midpoint_pixel,
        num_vert_pairs_valid,  # Valid by distance, not necessarily in bounding box
        num_hor_pairs_valid,  # Valid by distance, not necessarily in bounding box
        fig1,  # Final chosen BB vert lines
        fig2,  # Final chosen hor BB lines
        warnings_list,
    )


@monitored
def tube_to_tube_translate(src_midpoint_pixel, target_image):
    # Find diff between src tube midpoint and target tube midpoint - translate target mask to align values

    h, w, channels = target_image.shape
    target_roi_mask, target_tube_midpoint = data_loading.get_rough_masks_2(target_image)

    tx = src_midpoint_pixel[0] - target_tube_midpoint[0]
    ty = src_midpoint_pixel[1] - target_tube_midpoint[1]

    translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])

    translated_mask = cv2.warpAffine(target_roi_mask, translation_matrix, (w, h))
    translated_mask = img_as_ubyte(translated_mask)

    return translated_mask


@monitored
def transform_predicted_roi(model_filename, translated_mask):
    loaded_model = None
    warnings_list = []
    try:
        with open(model_filename, "rb") as file:
            loaded_model = pickle.load(file)
        # print("Model loaded successfully.")
    except FileNotFoundError:
        warnings_list.append(f"Model file '{model_filename}' not found.")
    except Exception as e:
        warnings_list.append(f"Issue loading model '{model_filename}'")

    transformed_mask = cv2.warpPerspective(
        translated_mask,
        cv2.invert(loaded_model)[1],
        (translated_mask.shape[1], translated_mask.shape[0]),
    )

    # transformed_mask = img_as_ubyte(transformed_mask)

    return transformed_mask, warnings_list


@monitored
def final_roi_extraction(image, translated_mask):
    # target_roi_mask = target_roi_mask.astype("uint8")

    # Extract same coords where target mask == 1 for final ROI
    final_roi = cv2.bitwise_and(image, image, mask=translated_mask)

    # cutout = cv2.bitwise_not(final_roi)

    # fig, ax = plt.subplots(1, 3, figsize=(10, 5))
    # ax[0].imshow(image)
    # ax[0].set_title("Image")

    # ax[1].imshow(final_roi)
    # ax[1].set_title("ROI")
    # ax[2].imshow(cutout)

    # TODO - Checks in here

    return final_roi


@monitored
def get_final_eval_metrics(final_roi_predicted, final_roi_ground_truth):

    y_true = final_roi_ground_truth.flatten() > 0
    y_pred = final_roi_predicted.flatten() > 0

    jaccard = jaccard_score(y_true, y_pred, pos_label=1)
    dice = 2 * jaccard / (1 + jaccard)

    return jaccard, dice
