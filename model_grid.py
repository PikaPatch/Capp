"""Choose a model input grid that keeps the volume's proportions."""
from math import prod


NETWORK_INPUT_VOXELS = 256 * 352 * 224
NETWORK_GRID_MULTIPLE = 16


def model_input_shape(volume_shape):
    """Scale an isotropic volume to the model's usual voxel budget.

    The segmentation networks downsample four times, so each input axis must
    be a multiple of 16. Scaling all axes by the same factor preserves the
    physical proportions of the already calibrated volume. Rounding each axis
    to the required multiple of 16 introduces only a small size difference.
    """
    shape = tuple(int(value) for value in volume_shape)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError("volume_shape must contain three positive dimensions")

    scale = min(1.0, (NETWORK_INPUT_VOXELS / prod(shape)) ** (1 / 3))
    multiple = NETWORK_GRID_MULTIPLE
    return tuple(
        max(multiple, int(round(value * scale / multiple)) * multiple)
        for value in shape
    )
