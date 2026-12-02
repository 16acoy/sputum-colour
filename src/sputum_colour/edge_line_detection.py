import cv2
import matplotlib.pyplot as plt
import numpy as np
from sputum_colour.performance import monitored
from sputum_colour import roi_logging


@monitored
def edge_detect(
    image,
    blur_ksize,
    edge_detector_type,
    canny_L2gradient,
    canny_threshold1,
    canny_threshold2,
    canny_aperture_size,
):

    blurred = cv2.bilateralFilter(image, d=9, sigmaColor=75, sigmaSpace=75)
    blurred = cv2.bilateralFilter(blurred, d=9, sigmaColor=75, sigmaSpace=75)

    if edge_detector_type == "Canny":
        if canny_L2gradient == None and canny_aperture_size == None:
            edge_only_image = cv2.Canny(
                blurred, threshold1=canny_threshold1, threshold2=canny_threshold2
            )
        elif canny_L2gradient == None:
            edge_only_image = cv2.Canny(
                blurred,
                threshold1=canny_threshold1,
                threshold2=canny_threshold2,
                apertureSize=canny_aperture_size,
            )
        elif canny_aperture_size == None:
            edge_only_image = cv2.Canny(
                blurred,
                threshold1=canny_threshold1,
                threshold2=canny_threshold2,
                L2gradient=canny_L2gradient,
            )
        else:
            edge_only_image = cv2.Canny(
                blurred,
                threshold1=canny_threshold1,
                threshold2=canny_threshold2,
                apertureSize=canny_aperture_size,
                L2gradient=canny_L2gradient,
            )

        # fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        # ax[0].imshow(image, cmap="gray")
        # ax[0].set_title("Original Image")
        # ax[1].imshow(edge_only_image, cmap="gray")
        # ax[1].set_title("Edge Image")
        # plt.tight_layout()
        # plt.show()
        return edge_only_image

    else:
        raise roi_logging.ROIPipelineError("Only Canny edge detector is supported.")


@monitored
def hough_detect_for_test_tube(
    edge_only_image,
    rough_mask,
    hough_shape,
    rho,
    theta,
    hough_line_threshold_vert_lines,
    hough_line_threshold_hor_lines,
    min_line_length,
    max_line_gap,
    src_image,
):

    warnings_list = []

    if hough_shape == "lines":
        vert_lines = cv2.HoughLinesP(
            edge_only_image,
            rho,
            theta,
            hough_line_threshold_vert_lines,
            minLineLength=min_line_length,
            maxLineGap=max_line_gap,
        )

        if vert_lines is None:
            warnings_list.append(("Error", "No hough lines detected at all (case 1)"))
            return None, None, None, None, warnings_list

        hor_lines = cv2.HoughLinesP(
            edge_only_image,
            rho,
            theta,
            hough_line_threshold_hor_lines,
            minLineLength=min_line_length,
            maxLineGap=max_line_gap,
        )

        if hor_lines is None:
            warnings_list.append(("Error", "No hough lines detected at all (case 2)"))
            return None, None, None, None, warnings_list

        results = [lines for lines in [vert_lines, hor_lines]]
        if results:
            all_lines = np.vstack(results)
            num_lines_total = len(all_lines)
        # else:
        # all_lines = np.empty((0, 1, 4), dtype=np.int32)

        # Draw all hough lines
        # src_copy = src_image.copy()
        # for line in all_lines:
        # x1, y1, x2, y2 = line.tolist()
        # cv2.line(src_copy, (x1, y1), (x2, y2), (0, 0, 0), 3)

        # fig, ax = plt.subplots()
        # ax.imshow(cv2.cvtColor(src_copy, cv2.COLOR_BGR2RGB))
        # ax.set_title("All hough lines Image")

        # Check for lines within rough test tube region mask
        lines_in_tube_mask_vert = []
        if vert_lines is not None:
            for line in vert_lines:
                x1, y1, x2, y2 = line.tolist()
                # Check if start and end of detected line are within rough target mask for test tube
                if rough_mask[y1][x1] == 1 and rough_mask[y2][x2] == 1:
                    lines_in_tube_mask_vert.append(line)
                    # cv2.line(
                    #    edge_only_image, (x1, y1), (x2, y2), (255, 0, 0), 3
                    # )  # Draw lines to check

        if len(lines_in_tube_mask_vert) == 0:
            warnings_list.append(
                ("Error", "No hough lines detected in region mask (case 1)")
            )
            return None, None, None, None, warnings_list

        lines_in_tube_mask_hor = []
        if hor_lines is not None:
            for line in hor_lines:
                x1, y1, x2, y2 = line.tolist()
                # Check if start and end of detected line are within rough target mask for test tube
                if rough_mask[y1][x1] == 1 and rough_mask[y2][x2] == 1:
                    lines_in_tube_mask_hor.append(line)
                    # cv2.line(
                    #    edge_only_image, (x1, y1), (x2, y2), (255, 0, 0), 3
                    # )  # Draw lines to check

        if len(lines_in_tube_mask_hor) == 0:
            warnings_list.append(
                ("Error", "No hough lines detected in region mask (case 2)")
            )
            return None, None, None, None, warnings_list

        return (
            lines_in_tube_mask_vert,
            lines_in_tube_mask_hor,
            all_lines,
            num_lines_total,
            warnings_list,
        )

    else:
        raise roi_logging.ROIPipelineError(
            "Only Hough LINES (not circles etc) are currently supported."
        )
