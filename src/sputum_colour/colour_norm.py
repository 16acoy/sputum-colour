import numpy as np
import cv2
from cv2 import imwrite, imshow, findContours
from skimage.morphology import isotropic_opening
from sputum_colour import colour_logging
from numpy.polynomial.polynomial import polyval2d
from skimage.measure import ransac


def get_intensity_candidate_card_mask(image_grey):
    perc_90 = np.percentile(image_grey, 90)
    threshold = 0.5 * perc_90
    mask = np.where(image_grey < threshold, 1, 0)

    return mask


def get_exact_card_mask(candidate_mask):

    warnings_list = []
    exact_mask = isotropic_opening(candidate_mask, 2).astype(np.uint8)
    # imwrite("img.png", exact_mask * 255)
    contours, hierarchy = findContours(
        exact_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # print(contours)
    # new = np.zeros(exact_mask.shape, dtype=np.uint8)
    # cont_img = cv2.drawContours(new, contours, -1, 255, 3)

    image_area = candidate_mask.shape[0] * candidate_mask.shape[1]
    print(image_area)
    keep_cont = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        # print(area)
        if area / image_area >= 0.12:
            keep_cont.append(cnt)

    new = np.zeros(exact_mask.shape, dtype=np.uint8)
    cont_img = cv2.drawContours(new, keep_cont, -1, 255, 3)

    if len(keep_cont) > 1:
        warnings_list.append(
            ("Error", "More than one large contour identified for grey card.")
        )

    return cont_img, keep_cont, warnings_list


def sample_grey_card_mask(image, contours):
    ((center_x, center_y), (width, height), angle) = cv2.minAreaRect(contours[0])
    sample_rect = ((center_x, center_y), (width / 2, height / 2), angle)
    box = np.int32(cv2.boxPoints(sample_rect))
    print(box)
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [box], color=255)

    return mask


def get_card_ref_levels(image, mask):

    mask_bool = mask.astype(bool)
    if not np.any(mask_bool):
        medians = np.full(image.shape[-1], np.nan)
    else:
        medians = np.median(image[mask_bool], axis=0)

    return medians


def check_for_clipping():
    pass


#######################
class IlluminationPolynomial:
    @staticmethod
    def _design_matrix(x, y):
        return np.column_stack((np.ones_like(x), x, y, x * x, x * y, y * y))

    @classmethod
    def from_estimate(cls, data):
        if data.ndim != 2 or data.shape[1] != 3 or data.shape[0] < 6:
            return None

        x, y, values = data.T
        design = cls._design_matrix(x, y)
        if np.linalg.matrix_rank(design) < 6:
            return None

        model = cls()
        model.coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        return model

    def residuals(self, data):
        x, y, values = data.T
        predicted = self._design_matrix(x, y) @ self.coefficients
        return np.abs(values - predicted)


def downsample_image(linear_rgb_image):
    downsampled = cv2.resize(
        linear_rgb_image, dsize=None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA
    )
    return downsampled


def fit_luminance_model(downsampled_image, x_grid, y_grid, seed):
    height, width = downsampled_image.shape[:2]

    # Define data as N x 3 (where 3 is x,y,lum) - normalised coords
    luminances = np.mean(downsampled_image, axis=2)
    data = np.column_stack(
        (
            x_grid.ravel(),
            y_grid.ravel(),
            luminances.ravel(),
        )
    )

    # Fit using ransac
    model_robust, inliers = ransac(
        data,
        IlluminationPolynomial,
        min_samples=6,
        residual_threshold=0.02,
        rng=seed,
        max_trials=1000,
    )

    # Convert inliers back to image coordinates to define board mask
    board_mask = inliers.reshape(height, width)

    return board_mask


def fit_channel_illumination_model_on_board_mask(
    channel, linear_rgb_image, x_grid, y_grid, board_mask, seed
):

    data = np.column_stack(
        (
            x_grid[board_mask],
            y_grid[board_mask],
            linear_rgb_image[:, :, channel][board_mask],
        )
    )

    # Fit using ransac
    model_robust, inliers = ransac(
        data,
        IlluminationPolynomial,
        min_samples=6,
        residual_threshold=0.02,
        rng=seed,
        max_trials=1000,
    )

    return model_robust


def get_board_ref_levels(channel, image, board_mask):
    mask_bool = board_mask.astype(bool)

    if not np.any(mask_bool):
        medians = np.full(image.shape[-1], np.nan)
    else:
        medians = np.median(image[mask_bool], axis=0)

    return medians[channel]


######################
# MAIN FUNCTIONS
######################


def grey_card_sample(linear_rgb_image, image_grey):
    # Returns grey card reference/anchor level per channel
    candidate_mask = get_intensity_candidate_card_mask(image_grey)

    cont_img, contours, warnings_list = get_exact_card_mask(candidate_mask)

    sample_mask = sample_grey_card_mask(linear_rgb_image, contours)

    grey_card_ref_levels = get_card_ref_levels(linear_rgb_image, sample_mask)

    check_for_clipping()

    return cont_img, grey_card_ref_levels, warnings_list


def fit_illumination_models(linear_rgb_image, seed):
    # Returns illumination model per channel and board ref levels per channel

    downsampled_image = downsample_image(linear_rgb_image)
    height, width = downsampled_image.shape[:2]
    x_coords = np.linspace(-1.0, 1.0, width)
    y_coords = np.linspace(-1.0, 1.0, height)
    x_grid_down, y_grid_down = np.meshgrid(x_coords, y_coords)

    board_mask = fit_luminance_model(downsampled_image, x_grid_down, y_grid_down, seed)

    # Find board mask pixels in full res image
    source_height, source_width = linear_rgb_image.shape[:2]
    board_mask_full = cv2.resize(
        board_mask.astype(np.uint8),
        (source_width, source_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    # board_pixels = linear_rgb_image[board_mask_full]

    height, width = linear_rgb_image.shape[:2]
    x_coords = np.linspace(-1.0, 1.0, width)
    y_coords = np.linspace(-1.0, 1.0, height)
    x_grid_full, y_grid_full = np.meshgrid(x_coords, y_coords)

    # Get illumination model and ref values per channel
    illumination_models = []
    board_ref_levels = []
    for channel in range(3):  # BGR
        illumination_models.append(
            fit_channel_illumination_model_on_board_mask(
                channel,
                linear_rgb_image,
                x_grid_full,
                y_grid_full,
                board_mask_full,
                seed,
            )
        )
        board_ref_levels.append(
            get_board_ref_levels(channel, downsampled_image, board_mask)
        )

    return illumination_models, board_ref_levels


def flat_field_correct():  # r/g/b1, r/g/b2):
    # Takes both outputs of fit_illumination_models
    # Returns image with constant illumination
    pass
    # return corrected_image


def tone_normalisation():  # corrected_image, r/g/b2, r/g/b_grey_card):
    pass
