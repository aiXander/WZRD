"""
Projection surface detection for projection mapping.

Finds the projector's throw (the quad of light it casts while showing full
white) in a photo and returns a perspective-corrected crop plus the corners.
The finding itself lives in `wzrd.throw.find_throw` (light maps with point
lights cut out, straight sides fitted with RANSAC, edges refined at high
resolution, a confidence + warnings); this module crops, previews and does I/O.

Example usage:
    from wzrd import detect_projection_area, detect_projection_from_array

    # Detect from file and save outputs
    cropped, info = detect_projection_area(
        "photo.jpg",
        output_path="cropped.png",
        preview_path="preview.png"
    )
    corners = info['corners']            # normalised, may lie outside 0-1
    info['detection']['confidence']      # 0-1; info['detection']['warnings']

    # Detect from numpy array, helped by an ambient (projector off) photo
    cropped, info = detect_projection_from_array(image_array, ambient=ambient_array)
"""

import cv2
import numpy as np
from typing import Optional, Sequence, Tuple, Union
from pathlib import Path

from .utils import parse_aspect_ratio, compute_target_dimensions, DebugContext
from .throw import find_throw, order_quad

def order_points(pts: np.ndarray) -> np.ndarray:
    """Any 4 points -> TL, TR, BR, BL (angle sort: safe at any roll)."""
    return order_quad(pts)



def manual_corners_to_pixels(
    corners: Sequence[Sequence[float]],
    image_size: Tuple[int, int],
) -> np.ndarray:
    """
    Normalised manual corners (TL, TR, BR, BL in [0, 1]) -> a (4, 2) pixel array.

    Taken exactly as given (no reordering, no clamping): a hand-placed quad
    may sit slightly outside the photo, and the caller's order is the
    rectified frame's orientation.
    """
    pts = np.asarray(corners, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        raise ValueError("corners must be 4 [x, y] points (normalised TL, TR, BR, BL)")
    if np.any(pts < -0.5) or np.any(pts > 1.5):
        raise ValueError("corners are normalised to the photo (0-1); got values far outside it")
    w, h = image_size
    return pts * np.array([w, h], dtype=np.float32)


def apply_margin_to_corners(
    corners: np.ndarray,
    margin: float,
    image_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Adjust corners by a margin percentage.

    Args:
        corners: Array of 4 points (4, 2), ordered TL, TR, BR, BL
        margin: Fraction to adjust (positive = shrink inward, negative = expand outward)
                e.g., 0.02 = 2% smaller, -0.02 = 2% larger
        image_size: Optional (width, height) to clamp corners within bounds

    Returns:
        Adjusted corners array, clamped to image bounds if image_size provided
    """
    if margin == 0:
        adjusted = corners.copy()
    else:
        # Compute centroid
        centroid = corners.mean(axis=0)

        # Move each corner toward/away from centroid by margin percentage
        # Positive margin moves corners toward centroid (shrinks)
        # Negative margin moves corners away from centroid (expands)
        adjusted = corners.copy().astype(np.float32)
        for i in range(4):
            direction = centroid - corners[i]
            adjusted[i] = corners[i] + direction * margin

    # Clamp to image bounds if provided
    if image_size is not None:
        w, h = image_size
        adjusted[:, 0] = np.clip(adjusted[:, 0], 0, w - 1)
        adjusted[:, 1] = np.clip(adjusted[:, 1], 0, h - 1)

    return adjusted


def compute_natural_dimensions(corners: np.ndarray) -> Tuple[float, float]:
    """
    Compute the natural output dimensions from a quadrilateral.

    Args:
        corners: 4 corner points (TL, TR, BR, BL)

    Returns:
        (width, height) as floats
    """
    width_top = np.linalg.norm(corners[1] - corners[0])
    width_bottom = np.linalg.norm(corners[2] - corners[3])
    height_left = np.linalg.norm(corners[3] - corners[0])
    height_right = np.linalg.norm(corners[2] - corners[1])

    width = (width_top + width_bottom) / 2
    height = (height_left + height_right) / 2

    return width, height


def adjust_corners_for_aspect_ratio(
    corners: np.ndarray,
    target_aspect: float,
    tolerance: float = 0.01
) -> np.ndarray:
    """
    Adjust source corners to achieve target aspect ratio in warped output.

    This selects a subset of the quadrilateral by interpolating along edges,
    so that when the adjusted quad is perspective-warped, the result has
    exactly the target aspect ratio (center-cropped from the original region).

    Args:
        corners: 4 corner points (TL, TR, BR, BL) as (4, 2) array
        target_aspect: Target aspect ratio (width/height)
        tolerance: Skip adjustment if natural aspect is within this tolerance

    Returns:
        Adjusted corners that will produce target aspect ratio when warped
    """
    corners = corners.astype(np.float32)
    natural_width, natural_height = compute_natural_dimensions(corners)
    natural_aspect = natural_width / natural_height

    if abs(natural_aspect - target_aspect) / target_aspect < tolerance:
        return corners.copy()

    adjusted = corners.copy()

    if natural_aspect > target_aspect:
        # Natural is wider than target: crop width (inset left and right edges)
        new_width = natural_height * target_aspect
        crop_fraction = (natural_width - new_width) / (2 * natural_width)

        # Move TL and BL inward along top/bottom edges
        adjusted[0] = corners[0] + crop_fraction * (corners[1] - corners[0])  # TL toward TR
        adjusted[3] = corners[3] + crop_fraction * (corners[2] - corners[3])  # BL toward BR

        # Move TR and BR inward along top/bottom edges
        adjusted[1] = corners[1] - crop_fraction * (corners[1] - corners[0])  # TR toward TL
        adjusted[2] = corners[2] - crop_fraction * (corners[2] - corners[3])  # BR toward BL
    else:
        # Natural is taller than target: crop height (inset top and bottom edges)
        new_height = natural_width / target_aspect
        crop_fraction = (natural_height - new_height) / (2 * natural_height)

        # Move TL and TR downward along left/right edges
        adjusted[0] = corners[0] + crop_fraction * (corners[3] - corners[0])  # TL toward BL
        adjusted[1] = corners[1] + crop_fraction * (corners[2] - corners[1])  # TR toward BR

        # Move BL and BR upward along left/right edges
        adjusted[3] = corners[3] - crop_fraction * (corners[3] - corners[0])  # BL toward TL
        adjusted[2] = corners[2] - crop_fraction * (corners[2] - corners[1])  # BR toward TR

    return adjusted


def warp_perspective_crop(
    image: np.ndarray,
    corners: np.ndarray,
    output_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Extract and rectify the quadrilateral region from the image.

    Args:
        image: Source BGR image
        corners: 4 corner points (TL, TR, BR, BL) in pixel coordinates
        output_size: Optional (width, height) for output. If None, computed from corners.

    Returns:
        Perspective-corrected rectangular crop
    """
    corners = corners.astype(np.float32)

    # Compute output dimensions from the quadrilateral if not specified
    if output_size is None:
        # Width: average of top and bottom edge lengths
        width_top = np.linalg.norm(corners[1] - corners[0])
        width_bottom = np.linalg.norm(corners[2] - corners[3])
        width = int(max(width_top, width_bottom))

        # Height: average of left and right edge lengths
        height_left = np.linalg.norm(corners[3] - corners[0])
        height_right = np.linalg.norm(corners[2] - corners[1])
        height = int(max(height_left, height_right))
    else:
        width, height = output_size

    # Ensure minimum size
    width = max(width, 10)
    height = max(height, 10)

    # Define destination rectangle corners
    dst_corners = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ], dtype=np.float32)

    # Compute perspective transform matrix
    matrix = cv2.getPerspectiveTransform(corners, dst_corners)

    # Warp the image
    warped = cv2.warpPerspective(image, matrix, (width, height))

    return warped


def detect_projection_from_array(
    image: np.ndarray,
    margin: float = 0.0,
    debug_dir: Optional[str] = None,
    min_projection_fraction: float = 0.10,
    target_aspect_ratio: Optional[str] = None,
    output_resolution: Optional[int] = None,
    output_size: Optional[Tuple[int, int]] = None,
    corners: Optional[Sequence[Sequence[float]]] = None,
    ambient: Optional[np.ndarray] = None,
    refine_corners: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    Detect the projection area from a numpy array and return cropped image.

    Args:
        image: BGR input image as numpy array
        margin: Fraction to shrink crop inward (0.02 = 2% smaller than detected region)
        debug_dir: Optional directory to save debug images. If provided, intermediate
                   steps will be saved with numbered prefixes (01_, 02_, etc.)
        min_projection_fraction: Minimum fraction of image area the projection must cover
                                 (default: 0.10 = 10% of image)
        target_aspect_ratio: Optional target aspect ratio for output (e.g., "16:9", "4:3").
                             If provided, the source region will be center-cropped to achieve
                             exactly this aspect ratio in the output.
        output_resolution: Optional max dimension for output. If provided along with
                           target_aspect_ratio, output will be resized to exact dimensions.
        output_size: Optional exact (width, height) the whole detected quad is
                     rectified to, corners untouched — a locked project canvas
                     (the projector raster). Overrides the two arguments above.
        corners: Optional manual quad — 4 normalised (x, y) points in [0, 1]
                 (TL, TR, BR, BL) of *image*. Skips detection, and is used
                 exactly as given: no margin, no aspect adjustment.
        ambient: Optional BGR photo of the same view with the projector off;
                 the light that changed between the two helps find the throw.
        refine_corners: With `corners`: treat them as a rough guess and snap
                 them onto the light's edges (still no margin).

    Returns:
        Tuple of (cropped_image, info_dict):
            - cropped_image: Perspective-corrected crop of the projection area (BGR uint8)
            - info_dict containing:
                - corners: List of 4 (x, y) tuples normalized to [0, 1] (TL, TR, BR, BL)
                - corners_pixel: Corner coordinates in pixels
                - corners_crop: The quad actually rectified (after margin /
                  aspect adjustment), normalised like `corners` — feed it
                  back as `corners=` to reproduce the crop
                - manual_corners: True when `corners` was given
                - detection: `Throw.as_dict` — confidence 0-1, warnings,
                  method, per-side edge support (None for manual corners)
                - preview: Preview image with detected polygon highlighted
                - original_size: (width, height) of input image
                - cropped_size: (width, height) of output crop
                - margin: Margin value used
                - min_projection_fraction: Minimum projection fraction used
                - target_aspect_ratio: Target aspect ratio used (if any)
                - output_resolution: Output resolution used (if any)
    """
    if image is None or image.size == 0:
        raise ValueError("Invalid image array")

    h, w = image.shape[:2]

    # Create debug context
    debug = DebugContext(debug_dir)
    debug.save("input_original", image)

    manual = corners is not None
    detection = None
    if manual:
        corners = manual_corners_to_pixels(corners, (w, h))
        margin = 0.0
        target_aspect_ratio = None
        if refine_corners:
            throw = find_throw(image, ambient=ambient, seed=corners,
                               min_projection_fraction=min_projection_fraction, debug=debug)
            corners = throw.corners.astype(np.float32)
            detection = throw.as_dict((w, h))
    else:
        throw = find_throw(image, ambient=ambient, min_projection_fraction=min_projection_fraction, debug=debug)
        if throw is None:
            raise ValueError("Could not find the projector's light in the photo")
        # Not clamped: a corner off the photo is extrapolated from its sides,
        # and the crop shows black where the photo ends.
        corners = throw.corners.astype(np.float32)
        detection = throw.as_dict((w, h))
        debug.save_with_corners("detected_corners", image, corners, (255, 255, 0))

    # Store original detected corners (for preview)
    corners_detected = corners.copy()

    # Apply margin for the crop (clamped to image bounds); manual = as given
    corners_for_crop = corners.copy() if manual else apply_margin_to_corners(corners, margin)

    # Debug: show both detected and margin-adjusted corners
    if debug.enabled:
        vis = image.copy()
        pts_detected = corners_detected.astype(np.int32).reshape((-1, 1, 2))
        pts_crop = corners_for_crop.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts_detected], True, (0, 0, 255), 2)  # Red = detected
        cv2.polylines(vis, [pts_crop], True, (0, 255, 0), 2)       # Green = with margin
        debug.save("corners_detected_vs_margin", vis)

    # Apply aspect ratio adjustment if target is specified
    target_aspect = None
    if target_aspect_ratio is not None and output_size is None:
        target_aspect = parse_aspect_ratio(target_aspect_ratio)
        corners_for_crop = adjust_corners_for_aspect_ratio(corners_for_crop, target_aspect)

        if debug.enabled:
            vis = image.copy()
            pts_margin = corners_detected.astype(np.int32).reshape((-1, 1, 2))
            pts_aspect = corners_for_crop.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts_margin], True, (0, 0, 255), 2)  # Red = detected
            cv2.polylines(vis, [pts_aspect], True, (255, 0, 255), 2)  # Magenta = aspect-adjusted
            debug.save("corners_aspect_adjusted", vis)

    # Compute output size
    if output_size is None and target_aspect is not None and output_resolution is not None:
        output_size = compute_target_dimensions(target_aspect, output_resolution)

    # Extract the cropped region
    cropped = warp_perspective_crop(image, corners_for_crop, output_size=output_size)
    debug.save("final_cropped_output", cropped)

    # Normalised (detected corners, not margin-adjusted); may lie outside 0-1
    normalized_corners = [(float(x) / w, float(y) / h) for x, y in corners_detected]

    # Create preview image showing detected region
    preview = image.copy()

    # Draw the detected polygon edges
    pts = corners_detected.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(preview, [pts], True, (0, 0, 255), 3)  # Red polygon

    # Draw the actual crop polygon (may include margin and aspect adjustment)
    pts_crop_final = corners_for_crop.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(preview, [pts_crop_final], True, (0, 255, 0), 2)  # Green polygon (final crop area)

    # Draw corner points
    for i, corner in enumerate(corners_detected):
        pt = (int(corner[0]), int(corner[1]))
        cv2.circle(preview, pt, 10, (0, 0, 255), -1)  # Red filled circle
        cv2.circle(preview, pt, 12, (255, 255, 255), 2)  # White outline

        # Label the corner
        labels = ['TL', 'TR', 'BR', 'BL']
        cv2.putText(
            preview, labels[i],
            (pt[0] + 15, pt[1] + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

    info = {
        'corners': normalized_corners,
        'corners_pixel': corners_detected.tolist(),
        'corners_crop_pixel': corners_for_crop.tolist(),
        'corners_crop': [(float(x) / w, float(y) / h) for x, y in corners_for_crop],
        'manual_corners': manual,
        'detection': detection,
        'preview': preview,
        'original_size': (w, h),
        'cropped_size': (cropped.shape[1], cropped.shape[0]),
        'margin': margin,
        'min_projection_fraction': min_projection_fraction,
        'target_aspect_ratio': target_aspect_ratio,
        'output_resolution': output_resolution,
    }

    return cropped, info


def detect_projection_area(
    image_path: Union[str, Path],
    margin: float = 0.0,
    debug: bool = False,
    debug_dir: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = None,
    preview_path: Optional[Union[str, Path]] = None,
    min_projection_fraction: float = 0.10,
    target_aspect_ratio: Optional[str] = None,
    output_resolution: Optional[int] = None,
    output_size: Optional[Tuple[int, int]] = None,
    corners: Optional[Sequence[Sequence[float]]] = None,
    ambient: Optional[np.ndarray] = None,
    refine_corners: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    Detect the projection area in an image file and return cropped image.

    Args:
        image_path: Path to the input image
        margin: Fraction to shrink crop inward (0.02 = 2% smaller than detected region)
        debug: Whether to save debug images (legacy, sets debug_dir to 'debug_output')
        debug_dir: Directory to save debug images with numbered prefixes showing
                   each algorithm step. If None and debug=True, uses 'debug_output'.
        output_path: Optional path to save cropped output image
        preview_path: Optional path to save preview image with detection overlay
        min_projection_fraction: Minimum fraction of image area the projection must cover
                                 (default: 0.10 = 10% of image)
        target_aspect_ratio: Optional target aspect ratio for output (e.g., "16:9", "4:3").
                             If provided, the source region will be center-cropped to achieve
                             exactly this aspect ratio in the output.
        output_resolution: Optional max dimension for output. If provided along with
                           target_aspect_ratio, output will be resized to exact dimensions.
        output_size: Optional exact (width, height) the whole detected quad is
                     rectified to, corners untouched — a locked project canvas
                     (the projector raster). Overrides the two arguments above.
        corners: Optional manual quad (normalised TL, TR, BR, BL) — skips
                 detection; see `detect_projection_from_array`.
        ambient: Optional BGR array, the same view with the projector off.
        refine_corners: Snap `corners` onto the light's edges.

    Returns:
        Tuple of (cropped_image, info_dict) — the info of
        `detect_projection_from_array`, plus:
                - input_path: Path to input file
                - output_path: Path to output file (if saved)
                - preview_path: Path to preview file (if saved)
                - debug_dir: Path to debug output directory (if debug enabled)
    """
    image_path = Path(image_path)

    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    # Handle debug flag (legacy) vs debug_dir
    if debug and debug_dir is None:
        debug_dir = "debug_output"

    if debug_dir:
        print(f"Debug output will be saved to: {debug_dir}/")

    cropped, info = detect_projection_from_array(
        image,
        margin=margin,
        debug_dir=debug_dir,
        min_projection_fraction=min_projection_fraction,
        target_aspect_ratio=target_aspect_ratio,
        output_resolution=output_resolution,
        output_size=output_size,
        corners=corners,
        ambient=ambient,
        refine_corners=refine_corners,
    )

    if debug_dir:
        info['debug_dir'] = debug_dir

    # Add file path info
    info['input_path'] = str(image_path)

    # Save cropped output if path provided
    if output_path is not None:
        _params = [cv2.IMWRITE_WEBP_QUALITY, 90] if str(output_path).lower().endswith(".webp") else []
        cv2.imwrite(str(output_path), cropped, _params)
        info['output_path'] = str(output_path)

    # Save preview if path provided
    if preview_path is not None:
        cv2.imwrite(str(preview_path), info['preview'])
        info['preview_path'] = str(preview_path)

    return cropped, info


def _main():
    """CLI entry point for standalone usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Detect projection surface in an image'
    )
    parser.add_argument(
        'image_path',
        help='Path to the input image'
    )
    parser.add_argument(
        '-o', '--output',
        default='projection_crop.png',
        help='Output path for cropped image (default: projection_crop.png)'
    )
    parser.add_argument(
        '-p', '--preview',
        default='projection_preview.png',
        help='Output path for preview image (default: projection_preview.png)'
    )
    parser.add_argument(
        '-m', '--margin',
        type=float,
        default=0.0,
        help='Margin to shrink the final crop (0.02 = 2%% smaller)'
    )
    parser.add_argument(
        '--debug',
        nargs='?',
        const='debug_output',
        default=None,
        metavar='DIR',
        help='Save debug images to directory (default: debug_output). '
             'Images are numbered by algorithm step (01_, 02_, etc.)'
    )
    parser.add_argument(
        '--min-projection-fraction',
        type=float,
        default=0.10,
        help='Minimum fraction of image area the projection must cover to be detectable'
    )
    parser.add_argument(
        '-a', '--aspect-ratio',
        type=str,
        default=None,
        metavar='RATIO',
        help='Target aspect ratio for output (e.g., "16:9", "4:3", "1:1"). '
             'The detected region will be center-cropped to achieve this exact ratio.'
    )
    parser.add_argument(
        '-r', '--resolution',
        type=int,
        default=None,
        metavar='PIXELS',
        help='Output resolution (max dimension in pixels, e.g., 1920). '
             'Requires --aspect-ratio. Output will be resized to exact dimensions.'
    )

    args = parser.parse_args()

    # Validate resolution requires aspect-ratio
    if args.resolution is not None and args.aspect_ratio is None:
        parser.error("--resolution requires --aspect-ratio to be specified")

    try:
        cropped, info = detect_projection_area(
            args.image_path,
            margin=args.margin,
            debug_dir=args.debug,
            output_path=args.output,
            preview_path=args.preview,
            min_projection_fraction=args.min_projection_fraction,
            target_aspect_ratio=args.aspect_ratio,
            output_resolution=args.resolution,
        )

        corners = info['corners']

        # Print results
        print("Detected projection corners (normalized coordinates):")
        print(f"  Top-Left:     ({corners[0][0]:.4f}, {corners[0][1]:.4f})")
        print(f"  Top-Right:    ({corners[1][0]:.4f}, {corners[1][1]:.4f})")
        print(f"  Bottom-Right: ({corners[2][0]:.4f}, {corners[2][1]:.4f})")
        print(f"  Bottom-Left:  ({corners[3][0]:.4f}, {corners[3][1]:.4f})")
        print(f"\nOriginal size: {info['original_size']}")
        print(f"Cropped size:  {info['cropped_size']}")
        print(f"Margin:        {info['margin']*100:.1f}%")
        det = info.get('detection') or {}
        if det:
            print(f"Confidence:    {det['confidence']:.2f} ({det['method']})")
            for w in det['warnings']:
                print(f"  ! {w}")
        print(f"Min projection fraction: {info['min_projection_fraction']*100:.1f}%")
        if info['target_aspect_ratio']:
            print(f"Target aspect ratio: {info['target_aspect_ratio']}")
        if info['output_resolution']:
            print(f"Output resolution: {info['output_resolution']}")
        print(f"\nCropped image saved to: {args.output}")
        print(f"Preview saved to: {args.preview}")

        if args.debug:
            print(f"Debug images saved to: {args.debug}/")

        # Also print as array for easy copy-paste
        print(f"\nCorners as array: {corners}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == '__main__':
    exit(_main())
