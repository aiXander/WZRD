"""
Island extraction from color-segmented images.

Functions to find and crop connected components (islands) from
color-segmented images, where each distinct color represents a separate region.
"""

import cv2
import numpy as np
import json
import shutil
from pathlib import Path
from typing import Union, Optional, List, Dict, Tuple, Literal

from .utils import NANO_BANANA_SIZES, uncrop_array_to_size

Connectivity = Literal[4, 8]

# Aspect ratios crops (and their source_box) are padded to: Nano Banana's
# native sizes, as exact pixel ratios, so a keyframe rendered from a region's
# surface crop comes back at (nearly) the box's own aspect. Each entry is
# (width, height); `aspect_name` maps one back to "9:16" etc.
STANDARD_ASPECT_RATIOS: List[Tuple[int, int]] = list(NANO_BANANA_SIZES.values())


def aspect_name(aw: int, ah: int) -> str:
    """The "W:H" name of a STANDARD_ASPECT_RATIOS entry."""
    for name, size in NANO_BANANA_SIZES.items():
        if size == (aw, ah):
            return name
    return f"{aw}:{ah}"


def _closest_standard_aspect(w: int, h: int) -> Tuple[int, int]:
    """Return the standard aspect ratio (aw, ah) that requires the least padding.

    Always pads — the returned ratio guarantees dimensions >= (w, h).
    """
    def padding(aspect: Tuple[int, int]) -> int:
        new_w, new_h = _padded_dims(w, h, *aspect, multiple=1)
        return new_w * new_h - w * h

    return min(STANDARD_ASPECT_RATIOS, key=padding)  # first of equals, as before


def _padded_dims(w: int, h: int, aw: int, ah: int, multiple: int = 8) -> Tuple[int, int]:
    """Compute padded (new_w, new_h) >= (w, h) matching aspect aw:ah, rounded to *multiple*."""
    target_ratio = aw / ah
    if w / h >= target_ratio:
        new_w = w
        new_h = int(np.ceil(w * ah / aw))
    else:
        new_h = h
        new_w = int(np.ceil(h * aw / ah))
    # Round UP to nearest multiple
    new_w = int(np.ceil(new_w / multiple) * multiple)
    new_h = int(np.ceil(new_h / multiple) * multiple)
    return new_w, new_h


def _center_pad(image: np.ndarray, target_w: int, target_h: int, pad_value: int = 0) -> np.ndarray:
    """Center-pad an image (grayscale or color) to target dimensions with *pad_value*."""
    h, w = image.shape[:2]
    if w >= target_w and h >= target_h:
        return image
    pad_left = (target_w - w) // 2
    pad_right = target_w - w - pad_left
    pad_top = (target_h - h) // 2
    pad_bottom = target_h - h - pad_top
    if len(image.shape) == 3:
        value = [pad_value] * image.shape[2]
    else:
        value = pad_value
    return cv2.copyMakeBorder(image, pad_top, pad_bottom, pad_left, pad_right,
                              cv2.BORDER_CONSTANT, value=value)


def _extend_surface_crop(
    source_img: np.ndarray,
    x: int, y: int, w: int, h: int,
    target_w: int, target_h: int,
) -> np.ndarray:
    """Extend a surface crop to *target_w* x *target_h*, preferring real source pixels.

    1. Compute the expanded bounding box centred on the original (x, y, w, h).
    2. Clamp to source image bounds and extract what's available.
    3. Reflection-pad any remaining border that fell outside the source.
    """
    img_h, img_w = source_img.shape[:2]

    # How much to add before the box (in source coords); the rest goes after it
    pad_left = (target_w - w) // 2
    pad_top = (target_h - h) // 2

    # Desired region in source coordinates
    new_x = x - pad_left
    new_y = y - pad_top

    # Clamp to source bounds
    src_x1 = max(0, new_x)
    src_y1 = max(0, new_y)
    src_x2 = min(img_w, new_x + target_w)
    src_y2 = min(img_h, new_y + target_h)

    available = source_img[src_y1:src_y2, src_x1:src_x2].copy()

    # If available == target, we're done
    if available.shape[1] == target_w and available.shape[0] == target_h:
        return available

    # Reflection-pad the remaining edges
    ref_pad_left = src_x1 - new_x
    ref_pad_right = (new_x + target_w) - src_x2
    ref_pad_top = src_y1 - new_y
    ref_pad_bottom = (new_y + target_h) - src_y2

    return cv2.copyMakeBorder(
        available,
        ref_pad_top, ref_pad_bottom, ref_pad_left, ref_pad_right,
        cv2.BORDER_REFLECT_101,
    )


def _to_cielab(image: np.ndarray) -> np.ndarray:
    """Convert BGR uint8 image to float CIELAB (L* 0-100, a*/b* -128..127)."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] *= 100.0 / 255.0
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def _bgr_to_cielab_pixel(bgr: Tuple[int, int, int]) -> np.ndarray:
    """Convert a single BGR color to float CIELAB."""
    u8 = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2LAB)[0, 0]
    return np.array([
        u8[0] * 100.0 / 255.0,
        u8[1] - 128.0,
        u8[2] - 128.0,
    ], dtype=np.float32)


def _lab_centers_to_bgr(lab_centers: np.ndarray) -> np.ndarray:
    """Convert array of float CIELAB values (N,3) to BGR uint8 (N,3)."""
    u8 = np.empty((len(lab_centers), 1, 3), dtype=np.uint8)
    u8[:, 0, 0] = np.clip(lab_centers[:, 0] * 255.0 / 100.0, 0, 255).astype(np.uint8)
    u8[:, 0, 1] = np.clip(lab_centers[:, 1] + 128.0, 0, 255).astype(np.uint8)
    u8[:, 0, 2] = np.clip(lab_centers[:, 2] + 128.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_LAB2BGR).reshape(-1, 3)


def detect_colors(
    image: np.ndarray,
    min_pixel_fraction: float = 0.001,
    background_color: Tuple[int, int, int] = (0, 0, 0),
    background_threshold: float = 15.0,
    delta_e_threshold: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect distinct colors using greedy clustering in CIELAB color space.

    Automatically discovers the number of colors — no fixed cluster count
    needed.  Colors within ``delta_e_threshold`` (approximate CIE76 ΔE) of
    each other are merged into one cluster.  Works well for AI-generated
    flat-color images with small intra-region variation.

    Args:
        image: BGR image
        min_pixel_fraction: Minimum fraction of total pixels for a color
        background_color: Background color to exclude (BGR)
        background_threshold: ΔE from background below which a pixel is
            treated as background and excluded from clustering
        delta_e_threshold: ΔE threshold for merging similar colors.
            Lower = more sensitive to subtle color differences.

    Returns:
        Tuple of:
        - Array of detected colors (BGR, excluding background)
        - Foreground mask (bool ndarray, True = foreground pixel)
    """
    total_pixels = image.shape[0] * image.shape[1]
    min_pixel_count = int(total_pixels * min_pixel_fraction)

    # Convert to CIELAB (perceptually uniform)
    lab = _to_cielab(image)
    bg_lab = _bgr_to_cielab_pixel(background_color)

    # Foreground mask — pixels far enough from background
    delta_from_bg = np.sqrt(np.sum((lab - bg_lab) ** 2, axis=2))
    fg_mask = delta_from_bg > background_threshold

    fg_lab = lab[fg_mask]
    if len(fg_lab) == 0:
        return np.array([], dtype=np.uint8).reshape(0, 3), fg_mask

    # Light quantisation in LAB to reduce unique-pixel count for speed.
    # Clamp to delta_e_threshold so quantisation never exceeds clustering radius.
    q_step = min(2.0, delta_e_threshold) if delta_e_threshold > 0 else 2.0
    fg_lab_q = np.round(fg_lab / q_step).astype(np.int64)
    # Unique rows via one packed int64 key per pixel: np.unique(axis=0) is ~50x
    # slower. Offsetting each column to >= 0 keeps the rows' lexicographic order.
    lo = fg_lab_q.min(axis=0)
    span = fg_lab_q.max(axis=0) - lo + 1
    shifted = fg_lab_q - lo
    keys = (shifted[:, 0] * span[1] + shifted[:, 1]) * span[2] + shifted[:, 2]
    unique_keys, counts = np.unique(keys, return_counts=True)
    unique_q = np.stack([unique_keys // (span[1] * span[2]), unique_keys // span[2] % span[1],
                         unique_keys % span[2]], axis=1) + lo
    unique_lab = unique_q.astype(np.float32) * q_step

    # Greedy clustering: largest group first, absorb within threshold. Distances
    # are only taken to the still-unassigned colours (kept in index order).
    assigned = np.zeros(len(unique_lab), dtype=bool)
    alive = np.arange(len(unique_lab))
    clusters: List[Tuple[np.ndarray, int]] = []

    for idx in np.argsort(-counts):
        if assigned[idx]:
            continue
        seed = unique_lab[idx]
        dists = np.sqrt(np.sum((unique_lab[alive] - seed) ** 2, axis=1))
        in_cluster = alive[dists <= delta_e_threshold]
        alive = alive[dists > delta_e_threshold]

        c_counts = counts[in_cluster]
        c_colors = unique_lab[in_cluster]
        total = int(np.sum(c_counts))
        center = np.sum(c_colors * c_counts[:, np.newaxis], axis=0) / total

        assigned[in_cluster] = True
        clusters.append((center, total))

    # Filter small clusters, sort largest first
    clusters = [(c, n) for c, n in clusters if n >= min_pixel_count]
    clusters.sort(key=lambda x: -x[1])

    if not clusters:
        return np.array([], dtype=np.uint8).reshape(0, 3), fg_mask

    lab_centers = np.array([c for c, _ in clusters], dtype=np.float32)
    return _lab_centers_to_bgr(lab_centers), fg_mask


def quantize_to_colors(
    image: np.ndarray,
    colors: np.ndarray,
    background_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Quantize image pixels to the nearest color from a palette.

    Args:
        image: BGR image
        colors: Array of colors to quantize to (BGR)
        background_color: Background color (BGR)

    Returns:
        Quantized image
    """
    # Add background to palette
    palette = np.vstack([np.array([background_color], dtype=np.uint8), colors])

    # Nearest palette colour per pixel by squared distance, exact in int32 (same
    # argmin as the Euclidean norm), one palette entry at a time: no (pixels, K, 3) array.
    pixels = image.reshape(-1, 3).astype(np.int32)
    best = np.full(len(pixels), np.iinfo(np.int32).max, dtype=np.int32)
    nearest_idx = np.zeros(len(pixels), dtype=np.intp)
    for k, color in enumerate(palette.astype(np.int32)):
        d = pixels - color
        d = np.einsum("ij,ij->i", d, d)
        closer = d < best  # strict: ties keep the earlier entry, as argmin does
        best[closer] = d[closer]
        nearest_idx[closer] = k

    return palette[nearest_idx].reshape(image.shape)


def extract_color_mask(
    image: np.ndarray,
    color: np.ndarray,
    tolerance: int = 10,
) -> np.ndarray:
    """
    Extract a binary mask for pixels matching a specific color.

    Args:
        image: BGR image
        color: Target color (BGR)
        tolerance: Color matching tolerance

    Returns:
        Binary mask (255 for matching pixels, 0 otherwise)
    """
    # Calculate distance from target color
    diff = np.abs(image.astype(np.int32) - color.astype(np.int32))
    distance = np.sum(diff, axis=2)

    # Create mask
    mask = (distance <= tolerance * 3).astype(np.uint8) * 255

    return mask


def find_islands(
    image: Union[np.ndarray, str, Path],
    min_area: int = 0,
    connectivity: Connectivity = 8,
) -> Tuple[List[Dict], np.ndarray, np.ndarray]:
    """
    Find connected components (islands) in a binary image.

    Args:
        image: Binary image (white regions on black) as numpy array or path
        min_area: Minimum area in pixels to include (filters noise)
        connectivity: 4 (orthogonal) or 8 (diagonal) pixel connectivity

    Returns:
        Tuple of:
        - List of island info dicts with keys: id, x, y, width, height, area_pixels, centroid
        - Labels image (same size as input, each pixel labeled with island ID)
        - Binary image that was processed
    """
    # Load image if path provided
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {image}")
    else:
        img = image
        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Ensure binary (clean up compression artifacts)
    _, binary_img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # Find connected components
    num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(
        binary_img, connectivity=connectivity
    )

    islands = []
    # Skip label 0 (background)
    for i in range(1, num_labels):
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        island_info = {
            'id': i,
            'x': int(x),
            'y': int(y),
            'width': int(w),
            'height': int(h),
            'area_pixels': int(area),
            'centroid': (float(centroids[i, 0]), float(centroids[i, 1])),
        }
        islands.append(island_info)

    return islands, labels_im, binary_img


def crop_island(
    image: np.ndarray,
    island: Dict,
) -> np.ndarray:
    """
    Crop a single island from the image.

    Args:
        image: Source image (grayscale or color)
        island: Island info dict with x, y, width, height

    Returns:
        Cropped image region
    """
    x, y = island['x'], island['y']
    w, h = island['width'], island['height']
    return image[y:y+h, x:x+w].copy()


def _write_region(
    full_mask: np.ndarray,
    index: int,
    color_hex: str,
    output_dir: Path,
    surface_img: Optional[np.ndarray],
    output_min_size: Optional[int],
    standardize_output_aspect: bool,
) -> Dict:
    """Write one region's files (full mask, tight crop, surface crop) and return
    its `islands.json` entry: everything derived from the mask, bbox included."""
    ys, xs = np.where(full_mask > 0)
    x_min, y_min = int(xs.min()), int(ys.min())
    width, height = int(xs.max()) - x_min + 1, int(ys.max()) - y_min + 1
    area_pixels = int(np.count_nonzero(full_mask))
    total_pixels = full_mask.shape[0] * full_mask.shape[1]

    # --- Primary output: full-resolution mask ---
    mask_filename = f"region_mask_{index:03d}_color_{color_hex}.webp"
    cv2.imwrite(str(output_dir / mask_filename), full_mask, [cv2.IMWRITE_WEBP_QUALITY, 90])

    # Round source crop dimensions down to multiples of 8
    crop_w = (width // 8) * 8
    crop_h = (height // 8) * 8

    region_info = {
        'region_mask': mask_filename,
        'source_box': {
            'x': x_min,
            'y': y_min,
            'width': int(crop_w) if crop_w >= 8 else int(width),
            'height': int(crop_h) if crop_h >= 8 else int(height),
        },
        'area_pixels': area_pixels,
        'area_fraction': round(area_pixels / total_pixels, 5),
        'color': f"#{color_hex}",
    }

    # --- Secondary aid output: tight crop (rescaled) ---
    if output_min_size is not None and crop_w >= 8 and crop_h >= 8:
        crop = full_mask[y_min:y_min+crop_h, x_min:x_min+crop_w].copy()

        out_w, out_h = crop_w, crop_h
        min_dim = min(crop_w, crop_h)
        if min_dim > 0:
            scale = output_min_size / min_dim
            out_w = int(round(crop_w * scale))
            out_h = int(round(crop_h * scale))

        # Ensure dimensions are multiples of 8
        out_w = max(8, (out_w // 8) * 8)
        out_h = max(8, (out_h // 8) * 8)

        # --- Aspect ratio standardization ---
        if standardize_output_aspect:
            aw, ah = _closest_standard_aspect(out_w, out_h)
            std_w, std_h = _padded_dims(out_w, out_h, aw, ah, multiple=8)
        else:
            std_w, std_h = out_w, out_h

        if (out_w, out_h) != (crop_w, crop_h):
            crop = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            _, crop = cv2.threshold(crop, 127, 255, cv2.THRESH_BINARY)

        # Pad mask crop to standardized dimensions (black padding)
        if (std_w, std_h) != (out_w, out_h):
            crop = _center_pad(crop, std_w, std_h, pad_value=0)

        crop_filename = f"region_crop_{index:03d}_color_{color_hex}.webp"
        cv2.imwrite(str(output_dir / crop_filename), crop, [cv2.IMWRITE_WEBP_QUALITY, 90])
        region_info['crop_filename'] = crop_filename
        if standardize_output_aspect and (std_w, std_h) != (out_w, out_h):
            region_info['standard_aspect'] = aspect_name(aw, ah)

        # Surface crop (same bbox / scale as the mask crop)
        if surface_img is not None:
            if standardize_output_aspect and (std_w, std_h) != (out_w, out_h):
                # Compute expanded source box and extend from source
                src_scale = min_dim / output_min_size if output_min_size > 0 else 1.0
                src_target_w = int(round(std_w * src_scale))
                src_target_h = int(round(std_h * src_scale))
                surface_crop = _extend_surface_crop(
                    surface_img, x_min, y_min, crop_w, crop_h,
                    src_target_w, src_target_h,
                )
                surface_crop = cv2.resize(surface_crop, (std_w, std_h), interpolation=cv2.INTER_LINEAR)
            else:
                surface_crop = surface_img[y_min:y_min+crop_h, x_min:x_min+crop_w].copy()
                if (out_w, out_h) != (crop_w, crop_h):
                    surface_crop = cv2.resize(surface_crop, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            surface_filename = f"region_crop_{index:03d}_color_{color_hex}_surface.webp"
            cv2.imwrite(str(output_dir / surface_filename), surface_crop, [cv2.IMWRITE_WEBP_QUALITY, 90])
            region_info['surface_filename'] = surface_filename

        # Update source_box to reflect padded dimensions for reprojection
        if standardize_output_aspect and (std_w, std_h) != (out_w, out_h):
            src_scale = min_dim / output_min_size if output_min_size > 0 else 1.0
            src_std_w = int(round(std_w * src_scale))
            src_std_h = int(round(std_h * src_scale))
            extra_w = src_std_w - crop_w
            extra_h = src_std_h - crop_h
            region_info['source_box'] = {
                'x': x_min - extra_w // 2,
                'y': y_min - extra_h // 2,
                'width': src_std_w,
                'height': src_std_h,
            }

    return region_info


def extract_color_regions(
    image: Union[np.ndarray, str, Path],
    output_dir: Union[str, Path],
    max_colors: int = 8,
    min_area_fraction: float = 0.01,
    background_color: Tuple[int, int, int] = (0, 0, 0),
    quantize: bool = True,
    output_min_size: Optional[int] = 512,
    surface: Optional[Union[np.ndarray, str, Path]] = None,
    delta_e_threshold: float = 5.0,
    background_threshold: float = 15.0,
    merge_same_color: bool = True,
    standardize_output_aspect: bool = True,
    frame_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Dict], Path]:
    """
    Extract color regions from a color-segmented image.

    Colors are discovered automatically via greedy clustering in CIELAB
    space — no need to know the number of regions upfront.  Each spatially
    connected component of each detected color becomes its own output region.

    Primary outputs per region:
        ``region_mask_NNN_color_RRGGBB.png`` — full-resolution binary mask
        (white pixels = this region, at source image resolution).

    Secondary aid outputs per region:
        ``region_crop_NNN_color_RRGGBB.png`` — tight crop of the mask,
        rescaled to ``output_min_size``.

    Args:
        image: Color-segmented image (BGR) as numpy array or path
        output_dir: Directory to save region masks and crops
        max_colors: Upper cap on number of distinct colors to keep
        min_area_fraction: Minimum area as fraction of total image (0.0-0.5)
        background_color: Background color to exclude (BGR)
        quantize: Whether to quantize image to clean up artifacts
        output_min_size: Target size for min(width, height) of cropped aid
                         outputs.  Set to None to disable crop generation.
        surface: Optional surface image to extract corresponding crops from.
                 If resolution differs from input, the input is resized to match
                 the surface resolution (surface is treated as ground truth).
        delta_e_threshold: CIELAB ΔE threshold for merging similar colors.
                           Lower = more sensitive to subtle differences.
        background_threshold: CIELAB ΔE from background below which pixels
                              are treated as background.
        merge_same_color: If True, all disconnected blobs of the same color
                          are combined into a single region. If False, each
                          spatially connected component is a separate region.
        standardize_output_aspect: If True, pad output crops to the closest
                          standard aspect ratio from STANDARD_ASPECT_RATIOS.
                          Masks are padded with black; surface crops are
                          extended from source pixels (reflection-padded at
                          image boundaries).  source_box is updated to match.
        frame_size: (width, height) of the project canvas when no *surface*
                    is given: the input is uncropped into it (same rule as
                    for a surface of another size).

    Returns:
        Tuple of (list of region info dicts, output directory path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load image if path provided
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {image}")
    else:
        img = image.copy()

    original_shape = img.shape[:2]

    # Load and prepare surface image if provided
    surface_img = None
    if surface is not None:
        if isinstance(surface, (str, Path)):
            surface_img = cv2.imread(str(surface), cv2.IMREAD_COLOR)
            if surface_img is None:
                raise FileNotFoundError(f"Could not load surface image: {surface}")
        else:
            surface_img = surface.copy()

        # Bring the segmentation map into the surface's frame. The map is a
        # model's re-render of the surface at its native size, so its crop is
        # undone exactly (uniform scale + black bands), never stretched (D8).
        surface_h, surface_w = surface_img.shape[:2]
        input_h, input_w = original_shape
        if (surface_w, surface_h) != (input_w, input_h):
            print(f"Uncropping input image from {input_w}x{input_h} to {surface_w}x{surface_h} (matching surface)")
            img = uncrop_array_to_size(img, (surface_w, surface_h))
            original_shape = img.shape[:2]

    elif frame_size is not None and (original_shape[1], original_shape[0]) != tuple(frame_size):
        print(f"Uncropping input image from {original_shape[1]}x{original_shape[0]} "
              f"to {frame_size[0]}x{frame_size[1]} (project canvas)")
        img = uncrop_array_to_size(img, tuple(frame_size))
        original_shape = img.shape[:2]

    total_pixels = original_shape[0] * original_shape[1]
    min_area_pixels = int(total_pixels * min_area_fraction)

    # Detect colors (auto-discovers count via CIELAB greedy clustering)
    colors, fg_mask = detect_colors(
        img,
        min_pixel_fraction=min_area_fraction,
        background_color=background_color,
        background_threshold=background_threshold,
        delta_e_threshold=delta_e_threshold,
    )
    colors = colors[:max_colors]

    if quantize:
        img = quantize_to_colors(img, colors, background_color)

    # Force near-background pixels to exact background color
    bg = np.array(background_color, dtype=np.uint8)
    img[~fg_mask] = bg

    # Save quantized image for reference
    cv2.imwrite(str(output_dir / 'quantized.webp'), img, [cv2.IMWRITE_WEBP_QUALITY, 90])

    # After quantization, pixels should be exact matches (tolerance=0)
    # Without quantization, allow some tolerance for compression artifacts
    color_tolerance = 0 if quantize else 10

    # Morphological kernel for cleaning thin artifacts
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    img_h, img_w = original_shape
    all_regions = []

    # Process each color.  When merge_same_color is True the whole color
    # mask is one region; otherwise split by connected components.
    region_counter = 0
    for color in colors:
        # Extract mask for this color
        mask = extract_color_mask(img, color, tolerance=color_tolerance)

        # Clean up thin edge artifacts with morphological opening
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, clean_kernel)

        if merge_same_color:
            # Treat all pixels of this color as a single region
            blobs = [mask] if np.count_nonzero(mask) >= min_area_pixels else []
        else:
            # Connected components — each spatial blob is its own island
            num_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
                mask, connectivity=8
            )
            blobs = [
                (cc_labels == cc_id).astype(np.uint8) * 255
                for cc_id in range(1, num_cc)
                if cc_stats[cc_id, cv2.CC_STAT_AREA] >= min_area_pixels
            ]

        for full_mask in blobs:
            color_hex = f"{color[2]:02x}{color[1]:02x}{color[0]:02x}"  # BGR to RGB hex
            region_counter += 1
            all_regions.append(_write_region(
                full_mask, region_counter, color_hex, output_dir,
                surface_img, output_min_size, standardize_output_aspect,
            ))

    # Save metadata - minimal info needed for reconstruction
    metadata = {
        'source_resolution': [original_shape[1], original_shape[0]],  # [width, height]
        'regions': all_regions,
    }

    json_path = output_dir / 'islands.json'
    with open(json_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    return all_regions, output_dir


# A crumb under this share of the canvas isn't its own piece on a split.
SPLIT_MIN_PIECE_FRACTION = 0.001
RegionEdit = Literal["merge", "fill_holes", "split", "remove", "restore", "assign", "paint"]
# Map pixels brighter than this (max channel) are colour, not background.
UNCLAIMED_MIN_LEVEL = 40
# Unclaimed slivers thinner than this (px) along region edges aren't pieces.
UNCLAIMED_OPEN_PX = 5


def fill_region_holes(
    mask: np.ndarray,
    others: np.ndarray,
    seal_gap: int = 0,
    max_hole_fraction: Optional[float] = None,
) -> np.ndarray:
    """*mask* with its holes filled: never taking a pixel another region holds.

    A hole is a patch of unclaimed pixels (in neither *mask* nor *others*) of
    which *mask* makes up at least half the outline. So it needn't be fully
    enclosed: a bite at the canvas edge, or against a neighbour, counts. The sky
    around a wall doesn't, whatever it touches.

    *seal_gap* first closes cracks up to that many pixels wide. A crack joins a
    hole to the sky, making one patch the region hardly outlines, so without
    this it stays open however big or small the hole is. *max_hole_fraction*
    (share of the canvas) leaves bigger holes open, say a window's panes when
    only specks should go. Sealed cracks are filled regardless of it.
    """
    region = mask > 0
    taken = others > 0
    if seal_gap > 0:
        # Odd, so the kernel has a centre: closes gaps up to size - 1 wide.
        size = (seal_gap + 1) // 2 * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        region = region | ((cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) > 0) & ~taken)
    free = ~(region | taken)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(free.astype(np.uint8), connectivity=4)
    if count <= 1:
        return region.astype(np.uint8) * 255
    # Outline per patch: its pixel edges against anything else, canvas border
    # included; `hugged` = those against this region.
    outline = np.zeros(count, dtype=np.int64)
    hugged = np.zeros(count, dtype=np.int64)
    padded_labels = np.pad(labels, 1)
    padded_region = np.pad(region, 1)
    inner = padded_labels[1:-1, 1:-1]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        beyond = padded_labels[1 + dy:padded_labels.shape[0] - 1 + dy, 1 + dx:padded_labels.shape[1] - 1 + dx]
        beyond_region = padded_region[1 + dy:padded_labels.shape[0] - 1 + dy, 1 + dx:padded_labels.shape[1] - 1 + dx]
        edge = (inner > 0) & (beyond != inner)
        outline += np.bincount(inner[edge], minlength=count)
        hugged += np.bincount(inner[edge & beyond_region], minlength=count)
    holes = np.flatnonzero(hugged * 2 >= outline)
    holes = holes[holes > 0]
    if max_hole_fraction is not None:
        holes = holes[stats[holes, cv2.CC_STAT_AREA] <= max_hole_fraction * mask.size]
    filled = region | np.isin(labels, holes)
    return filled.astype(np.uint8) * 255


def _load_mask(output_dir: Path, name: str) -> np.ndarray:
    img = cv2.imread(str(output_dir / name), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"can't read {output_dir / name}")
    return (img > 127).astype(np.uint8) * 255


def _others_mask(output_dir: Path, current: List[Dict], name: str, shape: Tuple[int, int]) -> np.ndarray:
    """Every current region of the run but *name*, as one mask."""
    others = np.zeros(shape, np.uint8)
    for r in current:
        if r["region_mask"] != name:
            others = cv2.bitwise_or(others, _load_mask(output_dir, r["region_mask"]))
    return others


def region_blobs(regions_dir: Union[str, Path]) -> Tuple[np.ndarray, List[Dict]]:
    """Every piece of a run: each disconnected blob of each current region, and
    each blob of *unclaimed* colour (on the map, in no region: dropped by the
    extraction's size floor, or freed by a remove). Needs `quantized.webp` for
    the unclaimed ones; a run made from a saved pack has none.

    Returns (labels, blobs): a uint32 map, 0 = nothing, k = `blobs[k - 1]`;
    each blob is `{region: mask name | None, area_fraction, box: [x, y, w, h],
    seed: [x, y]}`, the seed one of its pixels (what `assign` takes).
    """
    output_dir = Path(regions_dir)
    with open(output_dir / "islands.json") as f:
        current: List[Dict] = json.load(f)["regions"]
    labels: Optional[np.ndarray] = None
    blobs: List[Dict] = []

    def add(mask: np.ndarray, region: Optional[str]) -> None:
        count, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            return
        # First pixel of each component, in raster order: its seed.
        flat = lab.ravel()
        ids, first = np.unique(flat, return_index=True)
        offset = len(blobs)
        on = lab > 0
        labels[on] = lab[on].astype(np.uint32) + offset
        for k, idx in zip(ids, first, strict=True):
            if k == 0:
                continue
            x, y, w, h, area = (int(v) for v in stats[k])
            blobs.append({
                "region": region,
                "area_fraction": round(area / mask.size, 7),
                "box": [x, y, w, h],
                "seed": [int(idx % lab.shape[1]), int(idx // lab.shape[1])],
            })

    for r in current:
        mask = _load_mask(output_dir, r["region_mask"])
        if labels is None:
            labels = np.zeros(mask.shape, np.uint32)
        # A pixel two masks claim belongs to the first (masks shouldn't overlap).
        add(np.where(labels == 0, mask, 0).astype(np.uint8), r["region_mask"])
    if labels is None:
        raise ValueError(f"no regions in {output_dir}")
    unclaimed = _unclaimed_mask(output_dir, labels > 0)
    if unclaimed is not None:
        add(unclaimed, None)
    return labels, blobs


def _unclaimed_mask(output_dir: Path, claimed: np.ndarray) -> Optional[np.ndarray]:
    """Colour on the run's quantized map that no region holds, thin edge slivers opened away."""
    path = output_dir / "quantized.webp"
    if not path.exists():
        return None
    quantized = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if quantized is None or quantized.shape[:2] != claimed.shape:
        return None
    free = ((quantized.max(axis=2) > UNCLAIMED_MIN_LEVEL) & ~claimed).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (UNCLAIMED_OPEN_PX, UNCLAIMED_OPEN_PX))
    return cv2.morphologyEx(free, cv2.MORPH_OPEN, kernel)


# The fill preview: fits the popover twice over (retina), brightens the dim dark surface.
FILL_PREVIEW_MAX = (680, 520)
FILL_PREVIEW_SURFACE_GAIN = 3.0


def preview_fill_holes(
    regions_dir: Union[str, Path],
    mask: str,
    surface: Optional[Union[str, Path]] = None,
    seal_gap: int = 0,
    max_hole_fraction: Optional[float] = None,
) -> Tuple[float, bytes]:
    """What a ``fill_holes`` with these settings would add; nothing is written.

    Returns (added share of the canvas, a JPEG cut to the region: the surface,
    the region in its colour, what the fill adds in white).
    """
    output_dir = Path(regions_dir)
    with open(output_dir / "islands.json") as f:
        current: List[Dict] = json.load(f)["regions"]
    name = Path(mask).name
    entry = next((r for r in current if r["region_mask"] == name), None)
    if entry is None:
        raise ValueError(f"not a current region: {name}")
    before = _load_mask(output_dir, name)
    others = _others_mask(output_dir, current, name, before.shape)
    added = (fill_region_holes(before, others, seal_gap, max_hole_fraction) > 0) & (before == 0)

    surface_img = cv2.imread(str(surface), cv2.IMREAD_COLOR) if surface else None
    if surface_img is not None and surface_img.shape[:2] == before.shape:
        canvas = np.clip(surface_img.astype(np.float32) * FILL_PREVIEW_SURFACE_GAIN, 0, 255)
    else:
        canvas = np.zeros((*before.shape, 3), np.float32)
    hex_color = entry["color"].lstrip("#")
    bgr = np.array([int(hex_color[i:i + 2], 16) for i in (4, 2, 0)], np.float32)
    canvas[before > 0] = canvas[before > 0] * 0.45 + bgr * 0.55
    canvas[added] = 255

    x, y, w, h = cv2.boundingRect(((before > 0) | added).astype(np.uint8))
    pad = max(8, int(0.03 * max(w, h)))
    crop = canvas[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    scale = min(1.0, FILL_PREVIEW_MAX[0] / crop.shape[1], FILL_PREVIEW_MAX[1] / crop.shape[0])
    if scale < 1.0:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, jpeg = cv2.imencode(".jpg", crop.astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("couldn't encode the fill preview")
    return float(added.mean()), jpeg.tobytes()


def split_region(mask: np.ndarray) -> List[np.ndarray]:
    """*mask*'s disconnected pieces, biggest first. Crumbs join the nearest piece,
    so together the pieces are exactly *mask*."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = int(mask.size * SPLIT_MIN_PIECE_FRACTION)
    order = sorted(range(1, count), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    pieces = [i for i in order if stats[i, cv2.CC_STAT_AREA] >= min_area] or order[:1]
    crumbs = [i for i in order if i not in pieces]
    out = [(labels == i).astype(np.uint8) * 255 for i in pieces]
    if crumbs:
        nearest = np.argmin([cv2.distanceTransform(255 - p, cv2.DIST_L2, 3) for p in out], axis=0)
        for i in crumbs:
            crumb = labels == i
            out[int(np.bincount(nearest[crumb]).argmax())][crumb] = 255
    return out


def edit_regions(
    regions_dir: Union[str, Path],
    op: RegionEdit,
    masks: List[str],
    surface: Optional[Union[str, Path]] = None,
    output_min_size: Optional[int] = 512,
    standardize_output_aspect: bool = True,
    seal_gap: int = 0,
    max_hole_fraction: Optional[float] = None,
    points: Optional[List[Tuple[int, int]]] = None,
    color: Optional[str] = None,
    stroke: Optional[Union[str, Path, np.ndarray]] = None,
) -> Tuple[List[Dict], bool]:
    """Change an extracted run's regions by hand; returns (regions, changed).

    *masks* are `region_mask` names in the run's `islands.json`, which always
    lists the current regions. An edited region gets new files, with all its
    derived data (box, crops, area) redone. The old entry moves to the file's
    `retired` list and its files stay, so ``restore`` can undo any edit and a
    webview never shows a cached image.

    - ``merge``: ``[target, source, ...]``: the target takes in the sources, keeping its colour and place.
    - ``fill_holes``: ``[mask]``: see `fill_region_holes` (*seal_gap*, *max_hole_fraction*).
    - ``split``: ``[mask]``: its pieces replace it where it stood, biggest first.
    - ``remove``: ``[mask, ...]``.
    - ``restore``: every mask of an earlier state, in order; no files are written.
    - ``assign``: ``[target]``, or ``[]`` for a new region in *color* (hex) at the end:
      the pieces (see `region_blobs`) under *points* ``[(x, y), ...]`` move into it.
      A region they leave shrinks; one left empty goes.
    - ``paint``: as ``assign``, but what moves is every pixel of *stroke* (a canvas-size
      mask, white = painted; a file or an array), wherever it lands: on another
      region, on unclaimed colour or on black.

    A region an edit rewrites names the mask it came from in ``was``.
    """
    output_dir = Path(regions_dir)
    meta_path = output_dir / "islands.json"
    with open(meta_path) as f:
        meta = json.load(f)
    current: List[Dict] = meta["regions"]
    known = {r["region_mask"]: r for r in current + meta.get("retired", [])}
    names = [Path(m).name for m in masks]
    unknown = [n for n in names if n not in known]
    if op in ("assign", "paint"):
        if op == "paint" and stroke is None:
            raise ValueError("paint needs a stroke")
        return _assign(output_dir, meta, current, known, names, points or [], color, surface,
                       output_min_size, standardize_output_aspect, stroke if op == "paint" else None)
    if unknown or not names:
        raise ValueError(f"not a region of this run: {unknown or 'no masks given'}")
    if op != "restore" and (missing := [n for n in names if n not in {r["region_mask"] for r in current}]):
        raise ValueError(f"not a current region: {missing}")
    if op == "merge" and len(set(names)) < 2:
        raise ValueError("merge needs a target and at least one other region")
    if op == "remove" and len(set(names)) >= len(current):
        raise ValueError("can't remove every region")

    def load(name: str) -> np.ndarray:
        return _load_mask(output_dir, name)

    def write(mask: np.ndarray, like: Dict) -> Dict:
        nonlocal next_index
        entry = _write_region(mask, next_index, like["color"].lstrip("#"), output_dir, surface_img,
                              output_min_size, standardize_output_aspect)
        entry["was"] = like["region_mask"]
        next_index += 1
        return entry

    surface_img = None
    if surface is not None and op in ("merge", "fill_holes", "split"):
        surface_img = cv2.imread(str(surface), cv2.IMREAD_COLOR)
        if surface_img is None:
            raise FileNotFoundError(f"Could not load surface image: {surface}")
    next_index = 1 + max(int(n.split("_")[2]) for n in known)

    target = next((r for r in current if r["region_mask"] == names[0]), None)
    replaced: List[Dict] = []
    if op == "restore":
        regions = [known[n] for n in names]
    elif op == "remove":
        regions = [r for r in current if r["region_mask"] not in names]
    else:
        mask = load(names[0])
        if op == "merge":
            for name in names[1:]:
                mask = cv2.bitwise_or(mask, load(name))
            replaced = [write(mask, target)]
        elif op == "fill_holes":
            others = _others_mask(output_dir, current, names[0], mask.shape)
            filled = fill_region_holes(mask, others, seal_gap, max_hole_fraction)
            if np.array_equal(filled, mask):
                return current, False
            replaced = [write(filled, target)]
        else:
            pieces = split_region(mask)
            if len(pieces) < 2:
                return current, False
            replaced = [write(p, target) for p in pieces]
        gone = set(names[1:]) if op == "merge" else set()
        regions = []
        for r in current:
            if r is target:
                regions += replaced
            elif r["region_mask"] not in gone:
                regions.append(r)

    _save_run(meta_path, meta, known, regions, replaced)
    return regions, True


def _save_run(meta_path: Path, meta: Dict, known: Dict[str, Dict], regions: List[Dict], written: List[Dict]) -> None:
    """islands.json lists *regions*; every other entry it ever had stays under `retired`, for restore."""
    in_use = {r["region_mask"] for r in regions}
    meta["regions"] = regions
    meta["retired"] = [r for r in {**known, **{r["region_mask"]: r for r in written}}.values() if r["region_mask"] not in in_use]
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def _painted(
    output_dir: Path, current: List[Dict], target_name: Optional[str], stroke: Union[str, Path, np.ndarray]
) -> Tuple[Optional[np.ndarray], set]:
    """``paint``: the pixels a brush stroke moves (None if none) and the regions it takes them from."""
    if isinstance(stroke, np.ndarray):
        painted = stroke if stroke.ndim == 2 else stroke.max(axis=2)
    else:
        painted = cv2.imread(str(stroke), cv2.IMREAD_GRAYSCALE)
        if painted is None:
            raise FileNotFoundError(f"Could not load stroke: {stroke}")
    masks = {r["region_mask"]: _load_mask(output_dir, r["region_mask"]) for r in current}
    h, w = next(iter(masks.values())).shape
    if painted.shape[:2] != (h, w):
        painted = cv2.resize(painted, (w, h), interpolation=cv2.INTER_NEAREST)
    moved = painted > 127
    if target_name is not None:
        moved &= masks[target_name] == 0
    if not moved.any():
        return None, set()
    losers = {name for name, m in masks.items() if name != target_name and m[moved].any()}
    return moved, losers


def _assign(
    output_dir: Path,
    meta: Dict,
    current: List[Dict],
    known: Dict[str, Dict],
    names: List[str],
    points: List[Tuple[int, int]],
    color: Optional[str],
    surface: Optional[Union[str, Path]],
    output_min_size: Optional[int],
    standardize_output_aspect: bool,
    stroke: Optional[Union[str, Path, np.ndarray]] = None,
) -> Tuple[List[Dict], bool]:
    """`edit_regions` ``assign`` and ``paint`` (with *stroke*): see there."""
    if len(names) > 1:
        raise ValueError("assign takes one target region, or none for a new one")
    target_name = names[0] if names else None
    if target_name is not None and target_name not in {r["region_mask"] for r in current}:
        raise ValueError(f"not a current region: {target_name}")
    if target_name is None and not (color and len(color.lstrip("#")) == 6):
        raise ValueError("a new region needs a colour (#rrggbb)")

    if stroke is not None:
        moved, losers = _painted(output_dir, current, target_name, stroke)
        if moved is None:
            return current, False
    else:
        if not points:
            raise ValueError("assign needs at least one point")
        labels, blobs = region_blobs(output_dir)
        h, w = labels.shape
        picked = set()
        for x, y in points:
            x, y = int(x), int(y)
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"point ({x}, {y}) is off the {w}x{h} canvas")
            k = int(labels[y, x])
            # A new region takes any piece; an existing one, any not already its own.
            if k and (target_name is None or blobs[k - 1]["region"] != target_name):
                picked.add(k)
        if not picked:
            return current, False
        moved = np.isin(labels, list(picked))
        losers = {blobs[k - 1]["region"] for k in picked} - {None}
    surface_img = None
    if surface is not None:
        surface_img = cv2.imread(str(surface), cv2.IMREAD_COLOR)
        if surface_img is None:
            raise FileNotFoundError(f"Could not load surface image: {surface}")
    next_index = 1 + max(int(n.split("_")[2]) for n in known)
    written: List[Dict] = []

    def write(mask: np.ndarray, hex_color: str, was: Optional[str]) -> Dict:
        nonlocal next_index
        entry = _write_region(mask, next_index, hex_color.lstrip("#"), output_dir, surface_img,
                              output_min_size, standardize_output_aspect)
        if was:
            entry["was"] = was
        next_index += 1
        written.append(entry)
        return entry

    regions: List[Dict] = []
    for r in current:
        name = r["region_mask"]
        if name == target_name:
            regions.append(write(np.where(moved, 255, _load_mask(output_dir, name)).astype(np.uint8), r["color"], name))
        elif name in losers:
            rest = np.where(moved, 0, _load_mask(output_dir, name)).astype(np.uint8)
            if rest.any():
                regions.append(write(rest, r["color"], name))
        else:
            regions.append(r)
    if target_name is None:
        regions.append(write(moved.astype(np.uint8) * 255, color, None))
    _save_run(output_dir / "islands.json", meta, known, regions, written)
    return regions, True


# The swatch of a saved region when the segmentation map can't say (no map, or black under it).
PACK_FALLBACK_COLORS = ("ff4a52", "3cc8ff", "3ee08f", "ffb02e", "b48cff", "ff7ad9", "7af0ff", "d4ff4a")


def _color_under(mask: np.ndarray, color_map: Optional[np.ndarray]) -> Optional[str]:
    """The map's most common colour under *mask* as hex; None if there's only black there."""
    if color_map is None:
        return None
    px = color_map[mask > 0]
    px = px[px.max(axis=1) > 40]
    if not len(px):
        return None
    bins = (px >> 4).astype(np.int32) @ np.array([1, 16, 256])
    values, counts = np.unique(bins, return_counts=True)
    b, g, r = px[bins == values[counts.argmax()]].mean(axis=0).astype(int)
    return f"{r:02x}{g:02x}{b:02x}"


def compact_run(
    regions_dir: Union[str, Path],
    output_dir: Union[str, Path],
    ids: Optional[List[str]] = None,
    labels: Optional[List[str]] = None,
) -> List[Dict]:
    """Copy a run's *current* regions into a fresh run in *output_dir*: only
    their files (renumbered 001…, so `edit_regions` keeps working on it), the
    quantized map, and an `islands.json` with no `retired` history. Each entry
    gains its region `id` and `label` when given (parallel to the regions).
    Returns the new entries. *output_dir* must not exist yet."""
    src, out = Path(regions_dir), Path(output_dir)
    with open(src / "islands.json") as f:
        meta = json.load(f)
    current: List[Dict] = meta["regions"]
    if ids is not None and len(ids) != len(current):
        raise ValueError(f"{len(ids)} ids for {len(current)} regions")
    out.mkdir(parents=True)
    entries: List[Dict] = []
    for i, region in enumerate(current, start=1):
        entry = {k: v for k, v in region.items() if k != "was"}
        hexc = str(region.get("color") or "#000000").lstrip("#")
        for key, name in (("region_mask", f"region_mask_{i:03d}_color_{hexc}.webp"),
                          ("crop_filename", f"region_crop_{i:03d}_color_{hexc}.webp"),
                          ("surface_filename", f"region_crop_{i:03d}_color_{hexc}_surface.webp")):
            if region.get(key) and (src / region[key]).is_file():
                shutil.copyfile(src / region[key], out / name)
                entry[key] = name
            else:
                entry.pop(key, None)
        if ids is not None:
            entry["id"] = ids[i - 1]
        if labels is not None and i - 1 < len(labels) and labels[i - 1]:
            entry["label"] = labels[i - 1]
        entries.append(entry)
    if (src / "quantized.webp").is_file():
        shutil.copyfile(src / "quantized.webp", out / "quantized.webp")
    with open(out / "islands.json", "w") as f:
        json.dump({"source_resolution": meta.get("source_resolution"), "regions": entries}, f, indent=2)
    return entries


def regions_from_pack(
    pack_dir: Union[str, Path],
    regions: List[Dict],
    output_dir: Union[str, Path],
    surface: Optional[Union[str, Path]] = None,
    segmentation: Optional[Union[str, Path]] = None,
) -> Tuple[List[Dict], List[str]]:
    """Turn a built pack's *regions* (its manifest entries) back into a run in
    *output_dir*, so `edit_regions` and `build_pack` work on it as on a fresh
    extract. Returns (islands.json entries, their region ids).

    The pack is untouched. Its masks were feathered on build, so they're
    thresholded back to hard edges (a rebuild feathers once, not once more). A
    region keeps the pack's `source_box`, so its clips still fit a rebuild. The
    pack doesn't store colours: *segmentation* supplies them, else a fixed palette.
    """
    pack_dir, output_dir = Path(pack_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    surface_img = cv2.imread(str(surface), cv2.IMREAD_COLOR) if surface else None
    color_map = cv2.imread(str(segmentation), cv2.IMREAD_COLOR) if segmentation else None

    entries: List[Dict] = []
    ids: List[str] = []
    size: Tuple[int, int] = (0, 0)
    for region in regions:
        mask = _load_mask(pack_dir, region["mask"])
        if not mask.any():
            continue
        size = (mask.shape[1], mask.shape[0])
        if color_map is not None and color_map.shape[:2] != mask.shape[:2]:
            color_map = uncrop_array_to_size(color_map, size)
        color = _color_under(mask, color_map) or PACK_FALLBACK_COLORS[len(entries) % len(PACK_FALLBACK_COLORS)]
        entry = _write_region(mask, len(entries) + 1, color, output_dir, surface_img, 512, True)
        box = region.get("source_box")
        if box:
            entry["source_box"] = {"x": box[0], "y": box[1], "width": box[2] - box[0], "height": box[3] - box[1]}
        entries.append(entry)
        ids.append(region["id"])

    with open(output_dir / "islands.json", "w") as f:
        json.dump({"source_resolution": list(size), "regions": entries}, f, indent=2)
    return entries, ids


def reassemble_regions(
    metadata_path: Union[str, Path],
    processed_dir: Optional[Union[str, Path]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """
    Reassemble processed regions back into the original image layout.

    Args:
        metadata_path: Path to islands.json
        processed_dir: Directory containing processed region images
                       (default: same as metadata)
        output_path: Path to save the reassembled image (optional)

    Returns:
        Reassembled image
    """
    metadata_path = Path(metadata_path)

    with open(metadata_path, 'r') as f:
        metadata = json.load(f)

    if processed_dir is None:
        processed_dir = metadata_path.parent
    else:
        processed_dir = Path(processed_dir)

    # Create output image - support both old and new format
    if 'source_resolution' in metadata:
        canvas_w, canvas_h = metadata['source_resolution']
    else:
        size = metadata['source_image_size']
        canvas_w, canvas_h = size['width'], size['height']

    output = np.zeros((canvas_h, canvas_w), dtype=np.uint8)

    # Support both old 'islands' and new 'regions' key
    regions = metadata.get('regions', metadata.get('islands', []))

    # Place each region
    for region in regions:
        filename = region['filename']
        region_img = cv2.imread(str(processed_dir / filename), cv2.IMREAD_GRAYSCALE)

        if region_img is None:
            print(f"Warning: Could not load {filename}")
            continue

        # Support both old and new format for box coordinates
        if 'source_box' in region:
            box = region['source_box']
            x, y = box['x'], box['y']
            target_w, target_h = box['width'], box['height']
        else:
            x, y = region['x'], region['y']
            target_w, target_h = region['width'], region['height']

        # Resize animated crop to fit the original source box
        region_img = cv2.resize(
            region_img,
            (target_w, target_h),
            interpolation=cv2.INTER_LINEAR
        )
        # Re-threshold to keep it binary after interpolation
        _, region_img = cv2.threshold(region_img, 127, 255, cv2.THRESH_BINARY)

        # Clamp to canvas bounds
        place_h = min(target_h, canvas_h - y)
        place_w = min(target_w, canvas_w - x)

        # Blend (max) to handle overlapping regions
        existing = output[y:y+place_h, x:x+place_w]
        output[y:y+place_h, x:x+place_w] = np.maximum(
            existing,
            region_img[:place_h, :place_w]
        )

    if output_path:
        _params = [cv2.IMWRITE_WEBP_QUALITY, 90] if str(output_path).lower().endswith(".webp") else []
        cv2.imwrite(str(output_path), output, _params)

    return output


def crop_islands(
    image: Union[np.ndarray, str, Path],
    min_area: int = 0,
    connectivity: Connectivity = 8,
) -> List[Tuple[Dict, np.ndarray]]:
    """
    Find and crop all islands from a binary image.

    Args:
        image: Binary image (white regions on black)
        min_area: Minimum area in pixels
        connectivity: 4 or 8 pixel connectivity

    Returns:
        List of (island_info, cropped_image) tuples
    """
    islands, labels_im, binary_img = find_islands(image, min_area, connectivity)

    results = []
    for island in islands:
        crop = crop_island(binary_img, island)
        results.append((island, crop))

    return results


def save_islands(
    image: Union[np.ndarray, str, Path],
    output_dir: Union[str, Path],
    min_area: int = 0,
    connectivity: Connectivity = 8,
    save_json: bool = True,
) -> Tuple[List[Dict], Path]:
    """
    Find islands and save each as a separate image file.

    Args:
        image: Binary image (white regions on black)
        output_dir: Directory to save cropped islands
        min_area: Minimum area in pixels
        connectivity: 4 or 8 pixel connectivity
        save_json: Whether to save a JSON file with island metadata

    Returns:
        Tuple of (list of island info dicts with 'filename' added, output directory path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    islands, labels_im, binary_img = find_islands(image, min_area, connectivity)

    for island in islands:
        crop = crop_island(binary_img, island)
        filename = f"island_{island['id']}.webp"
        save_path = output_dir / filename
        cv2.imwrite(str(save_path), crop, [cv2.IMWRITE_WEBP_QUALITY, 90])
        island['filename'] = filename

    if save_json:
        json_path = output_dir / 'islands.json'
        with open(json_path, 'w') as f:
            json.dump(islands, f, indent=2)

    return islands, output_dir


def crop_islands_file(
    input_path: Union[str, Path],
    output_dir: Optional[Union[str, Path]] = None,
    min_area: int = 0,
    connectivity: Connectivity = 8,
) -> Tuple[List[Dict], Path]:
    """
    Process an image file and save island crops.

    Args:
        input_path: Path to binary segmentation map image
        output_dir: Output directory (default: same folder as input + '_islands')
        min_area: Minimum area in pixels
        connectivity: 4 or 8 pixel connectivity

    Returns:
        Tuple of (list of island info dicts, output directory path)
    """
    input_path = Path(input_path)

    if output_dir is None:
        output_dir = input_path.parent / f"{input_path.stem}_islands"

    return save_islands(
        str(input_path),
        output_dir,
        min_area=min_area,
        connectivity=connectivity,
    )


def _cli():
    """CLI entry point for ``python -m wzrd.islands``."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Extract color regions from segmented images'
    )
    parser.add_argument('input', help='Input image path')
    parser.add_argument('-o', '--output', help='Output directory')
    parser.add_argument('--max-colors', type=int, default=8,
                        help='Upper cap on number of distinct colors (default: 8)')
    parser.add_argument('--min-area', type=float, default=0.01,
                        help='Minimum region area as fraction of image (default: 0.01)')
    parser.add_argument('--no-quantize', action='store_true',
                        help='Skip quantization step')
    parser.add_argument('--output-min-size', type=int, default=512,
                        help='Rescale crops so min(w,h)=this value (default: 512, use 0 to disable)')
    parser.add_argument('--delta-e', type=float, default=15.0,
                        help='CIELAB deltaE threshold for merging similar colors (default: 15.0)')
    parser.add_argument('--bg-threshold', type=float, default=15.0,
                        help='CIELAB deltaE from background to treat as background (default: 15.0)')
    parser.add_argument('--surface', help='Optional surface image to extract corresponding crops from')
    parser.add_argument('--no-merge', action='store_true',
                        help='Split same-color disconnected blobs into separate regions')
    parser.add_argument('--no-standardize-aspect', action='store_true',
                        help='Disable padding crops to standard aspect ratios')

    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = args.output or input_path.parent / f"{input_path.stem}_regions"

    # Convert 0 to None to disable rescaling
    output_min_size = args.output_min_size if args.output_min_size > 0 else None

    regions, out_path = extract_color_regions(
        input_path,
        output_dir,
        max_colors=args.max_colors,
        min_area_fraction=args.min_area,
        quantize=not args.no_quantize,
        output_min_size=output_min_size,
        surface=args.surface,
        delta_e_threshold=args.delta_e,
        background_threshold=args.bg_threshold,
        merge_same_color=not args.no_merge,
        standardize_output_aspect=not args.no_standardize_aspect,
    )

    print(f"Extracted {len(regions)} color regions to {out_path}")
    for region in regions:
        box = region['source_box']
        surface_info = f" + {region['surface_filename']}" if 'surface_filename' in region else ""
        print(f"  - {region['region_mask']}{surface_info}: source_box ({box['x']}, {box['y']}, {box['width']}x{box['height']})")


if __name__ == '__main__':
    _cli()
