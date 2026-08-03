"""Utilities for restricting propagated labels to source-labelled Z slices."""

import numpy as np


def labelled_slice_mask(source_label):
    """Return the Z slices containing at least one foreground source label."""
    source_label = np.asarray(source_label)
    if source_label.ndim == 2:
        return np.asarray([np.any(source_label > 0)], dtype=bool)
    if source_label.ndim != 3:
        raise ValueError(
            "Expected source labels with shape [X,Y,Z] or [X,Y], got %s."
            % (source_label.shape,)
        )
    return np.any(source_label > 0, axis=(0, 1)).astype(bool)


def restrict_labels_to_slices(labels, allowed_slices):
    """Set labels outside an allowed Z-slice support to background."""
    output = np.asarray(labels).copy()
    allowed_slices = np.asarray(allowed_slices, dtype=bool).reshape(-1)
    if output.ndim == 2:
        if allowed_slices.size != 1:
            raise ValueError("A 2-D label requires exactly one slice flag.")
        if not allowed_slices[0]:
            output[...] = 0
        return output
    if output.ndim not in (3, 4):
        raise ValueError(
            "Expected labels with shape [X,Y,Z] or [T,X,Y,Z], got %s."
            % (output.shape,)
        )
    if output.shape[-1] != allowed_slices.size:
        raise ValueError(
            "Slice mask length %d does not match label Z size %d."
            % (allowed_slices.size, output.shape[-1])
        )
    if output.ndim == 3:
        output[:, :, ~allowed_slices] = 0
    else:
        output[:, :, :, ~allowed_slices] = 0
    return output
