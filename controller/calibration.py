"""Resolve explicit per-axis acquisition spacing preferences."""

SPACING_FIELDS = ('xy_spacing_um', 'z_spacing_um')


def resolve_spacing(manifest):
    """Use manual values unless that axis explicitly selects TIFF metadata."""
    requested = manifest.get('requested_spacing')
    from_metadata = manifest.get('spacing_from_metadata')
    if requested is None:
        # Preserve jobs created before spacing choices were explicit.
        confirmed = manifest.get('confirmed_spacing')
        requested = confirmed or {}
        from_metadata = {field: confirmed is None for field in SPACING_FIELDS}

    measured = manifest.get('measured', {})
    issues = manifest.get('calibration_issues', {})
    values = {}
    sources = {}
    required = {}
    for field in SPACING_FIELDS:
        if from_metadata.get(field, False):
            if field in measured and field not in issues:
                values[field] = measured[field]
                sources[field] = 'tiff_metadata'
            else:
                required[field] = issues.get(field, ['No usable TIFF calibration was found'])
        else:
            values[field] = requested.get(field)
            sources[field] = 'user'

    if manifest.get('anisotropic'):
        required['xy_spacing_um'] = issues.get(
            'xy_spacing_um', ['TIFF pixels are anisotropic. Resample to square XY pixels.']
        )
    return values, sources, required
