"""
WZRD - VJ Projection Mapping Utilities

A toolkit for processing images and videos for projection mapping,
including image darkening, background subtraction (the light the projector
sends), colour-region segmentation, and projection surface detection.

Example usage:
    from wzrd import darken_image, subtract_background, detect_projection_area, align_images

    # Darken an image for projection (gradient-weighted histogram equalization)
    darkened = darken_image(my_image, max_brightness=0.20)

    # The light to project: what a generated frame adds over the surface
    light, mask, info = subtract_background(generated, background)

    # Detect projection surface from a photo
    cropped, info = detect_projection_area("photo_of_projection.jpg", margin=0.02)

    # Align a well-lit photo to match a projection crop
    aligned, info = align_images(lit_surface, target_crop)
"""

__version__ = "0.1.0"

# Background subtraction (always available)
from .subtract import (
    subtract_background,
    subtract_background_file,
    subtract_background_video,
    subtract_media,
)

# Core image-processing primitives (always available via utils)
from .utils import (
    extract_creature,
    # Video files
    get_video_info,
    iter_video_frames,
    # Aspect ratio handling
    parse_aspect_ratio,
    get_aspect_ratio,
    aspect_ratios_match,
    compute_target_dimensions,
    ASPECT_RATIOS,
    # Image operations
    center_crop_to_aspect,
    normalize_image,
    align_to_reference,
    # Constants
    DEFAULT_BASE_RESOLUTION,
    ASPECT_RATIO_TOLERANCE,
)

__all__ = [
    # Version
    '__version__',
    # Darken (lazy)
    'darken_image',
    'darken_image_file',
    # Subtract
    'subtract_background',
    'subtract_background_file',
    'subtract_background_video',
    'subtract_media',
    'extract_creature',
    # Video files
    'get_video_info',
    'iter_video_frames',
    # Islands (lazy)
    'extract_color_regions',
    # Projection detection (lazy)
    'detect_projection_area',
    'detect_projection_from_array',
    # Alignment (lazy)
    'align_images',
    'align_images_file',
    'AlignmentResult',
    # Pack (lazy)
    'build_pack',
    # Growth fields, walking characters (lazy modules)
    'growth',
    'walker',
    # Wall model (lazy)
    'WallModel',
    'simulate',
    # Utils
    'parse_aspect_ratio',
    'get_aspect_ratio',
    'aspect_ratios_match',
    'compute_target_dimensions',
    'ASPECT_RATIOS',
    'center_crop_to_aspect',
    'normalize_image',
    'align_to_reference',
    'DEFAULT_BASE_RESOLUTION',
    'ASPECT_RATIO_TOLERANCE',
]


# Lazy imports for modules that may be missing or are run as __main__
def __getattr__(name):
    if name in ('darken_image', 'darken_image_file'):
        from . import darken
        return getattr(darken, name)
    if name in ('align_images', 'align_images_file', 'AlignmentResult'):
        from . import align
        return getattr(align, name)
    if name == 'extract_color_regions':
        from . import islands
        return getattr(islands, name)
    if name in ('WallModel', 'simulate'):
        from . import wall_model
        return getattr(wall_model, name)
    if name in ('detect_projection_area', 'detect_projection_from_array'):
        from . import detect
        return getattr(detect, name)
    if name in ('growth', 'walker'):  # a module: import_module, since `from . import` would recurse into here
        import importlib
        return importlib.import_module(f'.{name}', __name__)
    if name == 'build_pack':
        from .pack import build_pack as _fn
        return _fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
