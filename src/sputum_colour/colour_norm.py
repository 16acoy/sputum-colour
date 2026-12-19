import numpy as np
import cv2
from cv2 import imwrite, imshow, findContours
from skimage.morphology import isotropic_opening
from sputum_colour import colour_logging, data_loading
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
    keep_cont = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area / image_area >= 0.12:
            keep_cont.append(cnt)

    if len(keep_cont) > 1:
        warnings_list.append(
            ("Error", "More than one large contour identified for grey card.")
        )
    elif len(keep_cont) == 0:
        warnings_list.append(("Error", "No contours identified as possible grey card."))

    new = np.zeros(exact_mask.shape, dtype=np.uint8)
    cont_img = cv2.drawContours(new, keep_cont, -1, 255, 3)

    return cont_img, keep_cont, warnings_list


def sample_grey_card_mask(image, contours):
    ((center_x, center_y), (width, height), angle) = cv2.minAreaRect(contours[0])
    sample_rect = ((center_x, center_y), (width / 2, height / 2), angle)
    box = np.int32(cv2.boxPoints(sample_rect))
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
        if data.ndim != 2 or data.shape[1] < 3 or data.shape[0] < 6:
            return None

        x, y, values = data[:, :3].T
        design = cls._design_matrix(x, y)
        if np.linalg.matrix_rank(design) < 6:
            return None

        model = cls()
        model.coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
        return model

    def residuals(self, data):
        x, y, values = data[:, :3].T
        predicted = self._design_matrix(x, y) @ self.coefficients
        return np.abs(values - predicted)

    def apply_model(self, x, y):
        c0, cx, cy, cxx, cxy, cyy = self.coefficients
        il_val = c0 + cx * x + cy * y + cxx * x**2 + cxy * x * y + cyy * y**2
        return il_val


def neutral_pixel_mask(data):
    channels = data[:, 3:6]
    strongest = np.max(channels, axis=1)
    weakest = np.min(channels, axis=1)

    return (
        np.isfinite(channels).all(axis=1)
        & (weakest > 0)
        & (weakest >= 0.85 * strongest)  # MIN_CHANNEL_RATIO = 0.85
    )


def is_neutral_sample(data):
    # RANSAC calls this on each proposed sample.
    return bool(np.all(neutral_pixel_mask(data)))


def downsample_image(linear_rgb_image):
    downsampled = cv2.resize(
        linear_rgb_image, dsize=None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA
    )
    return downsampled


def fit_luminance_model(downsampled_image, x_grid, y_grid, valid_mask, seed):
    warnings_list = []
    height, width = downsampled_image.shape[:2]

    valid_flat = valid_mask.ravel()
    valid_indices = np.flatnonzero(valid_flat)

    # Define data as N x 3 (where 3 is x,y,lum) - normalised coords
    luminances = np.mean(downsampled_image, axis=2)
    channels = downsampled_image.reshape(-1, 3)[valid_flat]
    data = np.column_stack(
        (
            x_grid.ravel()[valid_flat],
            y_grid.ravel()[valid_flat],
            luminances.ravel()[valid_flat],
            channels,
        )
    )

    # Keep only neutral candidates so any resulting RANSAC inlier is also neutral.
    neutral = neutral_pixel_mask(data)
    data = data[neutral]
    valid_indices = valid_indices[neutral]

    # Fit using ransac
    try:
        model, inliers = ransac(
            data,
            IlluminationPolynomial,
            min_samples=10,
            residual_threshold=0.01,
            is_data_valid=is_neutral_sample,
            rng=seed,
            max_trials=1000,
        )
    except ValueError as exc:
        warnings_list.append(("Error", "Luminance RANSAC could not fit a model."))
        return None, warnings_list

    if model is None or inliers is None:
        warnings_list.append(("Error", "Luminance RANSAC returned no model / inliers."))
        return None, warnings_list

    board_flat = np.zeros(height * width, dtype=bool)
    board_flat[valid_indices[inliers]] = True
    board_mask = board_flat.reshape(height, width)

    return board_mask, warnings_list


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


def apply_correction(
    x_scaled, y_scaled, pixel_val, illumination_model, board_ref_level
):
    warnings_list = []
    illumination = float(illumination_model.apply_model(x_scaled, y_scaled))

    if not np.isfinite(illumination) or illumination <= 0:
        warnings_list.append(
            ("Error", f"Invalid predicted illumination {illumination}")
        )
        return None, warnings_list

    corrected_val = (board_ref_level / illumination) * pixel_val

    return corrected_val, warnings_list


######################
# MAIN FUNCTIONS
######################


def grey_card_sample(linear_rgb_image, image_grey):
    # Returns grey card reference/anchor level per channel
    candidate_mask = get_intensity_candidate_card_mask(image_grey)

    cont_img, contours, warnings_list = get_exact_card_mask(candidate_mask)
    if len(warnings_list) != 0:
        return None, None, warnings_list

    sample_mask = sample_grey_card_mask(linear_rgb_image, contours)

    grey_card_ref_levels = get_card_ref_levels(linear_rgb_image, sample_mask)

    check_for_clipping()

    return cont_img, grey_card_ref_levels, warnings_list


def fit_illumination_models(linear_rgb_image, seed):
    """Returns illumination model per channel and board ref levels per channel"""

    # Exclude rough tube mask pixels from board modelling (as should be outliers)
    tube_target_mask, _ = data_loading.get_rough_masks(linear_rgb_image)
    valid_mask_full = tube_target_mask == 0

    # Downsample image and normalise coordinates
    downsampled_image = downsample_image(linear_rgb_image)
    downsampled_tube_fraction = cv2.resize(
        (tube_target_mask != 0).astype(np.float32),
        (downsampled_image.shape[1], downsampled_image.shape[0]),
        interpolation=cv2.INTER_AREA,
    )
    valid_mask_down = downsampled_tube_fraction == 0
    down_height, down_width = downsampled_image.shape[:2]
    x_coords_down = np.linspace(-1.0, 1.0, down_width)
    y_coords_down = np.linspace(-1.0, 1.0, down_height)
    x_grid_down, y_grid_down = np.meshgrid(x_coords_down, y_coords_down)

    board_mask, warnings_list = fit_luminance_model(
        downsampled_image, x_grid_down, y_grid_down, valid_mask_down, seed
    )
    if len(warnings_list) != 0:
        return None, None, None, warnings_list

    # Find board mask pixels in full res image
    source_height, source_width = linear_rgb_image.shape[:2]
    board_mask_full = cv2.resize(
        board_mask.astype(np.uint8),
        (source_width, source_height),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)

    # Ensure no masked tube pixels enter the per-channel fits.
    board_mask_full &= valid_mask_full

    board_pixels = np.clip(
        np.where(board_mask_full[:, :, None], linear_rgb_image, 0) * 255,
        0,
        255,
    ).astype(np.uint8)

    x_coords_full = np.linspace(-1.0, 1.0, source_width)
    y_coords_full = np.linspace(-1.0, 1.0, source_height)
    x_grid_full, y_grid_full = np.meshgrid(x_coords_full, y_coords_full)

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

    return illumination_models, board_ref_levels, board_pixels, warnings_list


def flat_field_correct(illumination_models, board_ref_levels, linear_rgb_image):
    height, width = linear_rgb_image.shape[:2]
    x_coords = np.linspace(-1.0, 1.0, width)
    y_coords = np.linspace(-1.0, 1.0, height)
    x_grid, y_grid = np.meshgrid(x_coords, y_coords)

    illumination = np.stack(
        [model.apply_model(x_grid, y_grid) for model in illumination_models],
        axis=-1,
    )

    invalid = ~np.isfinite(illumination) | (illumination <= 0)
    if np.any(invalid):
        y, x, channel = np.argwhere(invalid)[0]
        value = illumination[y, x, channel]
        return None, [("Error", f"Invalid predicted illumination {value}")]

    refs = np.asarray(board_ref_levels).reshape(1, 1, 3)
    corrected_image = refs / illumination * linear_rgb_image[:, :, :3]
    return corrected_image, []


def tone_normalisation(image, grey_card_ref_levels, board_ref_levels):
    board_refs = np.asarray(board_ref_levels).reshape(1, 1, 3)
    card_refs = np.asarray(grey_card_ref_levels).reshape(1, 1, 3)

    exponents = np.log(0.18 / 0.80) / np.log(card_refs / board_refs)

    normalised_image = np.pow((0.80 * (image[:, :, :3] / board_refs)), exponents)
    return normalised_image
