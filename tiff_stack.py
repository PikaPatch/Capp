"""Shared ZIP stack selection and staging for Capp segmentation runners."""
import io
from pathlib import PurePosixPath
import re

import numpy as np
from PIL import Image

EMBRYO = 'sample'
FRAME_NAME = re.compile(r'(?P<sample>.+?)(?:_L1)?[-_]t(?:p)?(?P<t>\d+)(?:[-_][pz](?P<p>\d+))?$', re.I)
PLANE_NAME = re.compile(r'(.*?)(\d+)$')


def select_stack(archive, trace, requested_time):
    images = []
    for entry in archive.infolist():
        path = PurePosixPath(entry.filename)
        if path.suffix.lower() not in ('.tif', '.tiff') or any(p.startswith(('.', '__MACOSX')) for p in path.parts):
            continue
        match = FRAME_NAME.fullmatch(path.stem)
        if match:
            t = int(match['t'])
            plane = int(match['p']) if match['p'] else None
            series = match['sample']
        else:
            t = None
            numbered = PLANE_NAME.fullmatch(path.stem)
            series, plane = (numbered[1], int(numbered[2])) if numbered else (path.stem, None)
        images.append((t, series, plane, entry))
    if not images:
        raise ValueError('ZIP contains no TIFF images.')
    times = {t for t, _, _, _ in images}
    if None in times and len(times) > 1:
        raise ValueError('ZIP mixes TIFFs with and without timepoint identifiers.')
    candidates = (set(trace.time) if trace is not None else set()) if times == {None} else times
    if requested_time is None and len(candidates) != 1:
        raise ValueError('Select one timepoint with --timepoint to write one 3D NIfTI.')
    time = requested_time if requested_time is not None else int(next(iter(candidates)))
    selected = [(s, p, e) for t, s, p, e in images if t is None or t == time]
    if not selected:
        raise ValueError(f'Timepoint {time} has no TIFF images.')
    if trace is not None and time not in set(trace.time):
        raise ValueError(f'Timepoint {time} must have both TIFF images and CSV rows.')
    if len({s for s, _, _ in selected}) != 1:
        raise ValueError('Selected timepoint mixes image series. Supply one membrane channel from one embryo.')
    if len(selected) > 1:
        planes = [p for _, p, _ in selected]
        if None in planes or min(planes) not in (0, 1) or sorted(planes) != list(range(min(planes), min(planes)+len(planes))):
            raise ValueError('TIFF planes must be consecutive and unique, starting at 0 or 1.')
        selected.sort(key=lambda item: item[1])
    return time, [entry for _, _, entry in selected]


def stage_stack(archive, entries, folder, time, progress):
    folder.mkdir()
    shape = None
    depth = 0
    for entry in entries:
        with Image.open(io.BytesIO(archive.read(entry))) as image:
            frames = image.n_frames
            if len(entries) > 1 and frames != 1:
                raise ValueError('Supply either numbered single-plane TIFFs or one multipage Z-stack per timepoint.')
            total = len(entries) if len(entries) > 1 else frames
            for page in range(frames):
                image.seek(page)
                data = np.asarray(image)
                if data.ndim != 2 or data.dtype.kind not in 'uif' or not np.isfinite(data).all():
                    raise ValueError(f'Expected a numeric grayscale membrane plane in {entry.filename}.')
                if shape is not None and data.shape != shape:
                    raise ValueError(f'TIFF dimensions changed in {entry.filename}.')
                shape = data.shape
                depth += 1
                image.copy().save(folder / f'{EMBRYO}_L1-t{time:03d}-p{depth:02d}.tif', format='TIFF')
                progress.update(planes_done=depth, planes_total=total, percent=1 + 9 * depth // total)
    if depth < 2:
        raise ValueError('Segmentation needs a 3D stack containing at least two membrane planes.')
    return (*shape, depth)
