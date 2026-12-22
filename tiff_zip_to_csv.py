#!/usr/bin/env python3
"""Report TIFF plane numbers, XY pixel sizes and Z spacing from a ZIP archive."""
import argparse
import csv
import math
import os
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import BadZipFile, ZipFile

from controller.files import StageProgress

try:
    from PIL import Image
except ModuleNotFoundError:
    # Use the project's installed Pillow if invoked with the system Python.
    python = Path(__file__).resolve().parent / '.venv/bin/python'
    if __name__ == '__main__' and python.is_file() and Path(sys.prefix) != python.parent.parent:
        os.execv(str(python), [str(python), __file__, *sys.argv[1:]])
    raise


# ImageJ's unit applies to its spacing and to TIFF resolution with no physical unit.
MICROMETERS = {'um': 1, 'μm': 1, 'micron': 1, 'microns': 1, 'micrometer': 1,
               'micrometers': 1, 'nm': .001, 'mm': 1000, 'cm': 10000, 'inch': 25400}
PLANE = re.compile(r'(?:^|[_.-])(?:plane|slice|p|z)[_-]?(\d+)(?=$|[_.-])', re.I)


def file_plane(stem):
    match = PLANE.search(stem)
    if not match and not re.search(r'(?:^|[_.-])t(?:p)?\d+$', stem, re.I):
        match = re.search(r'(\d+)$', stem)
    return int(match[1]) if match else None


def positive(value):
    try:
        number = float(value)
    except (ValueError, TypeError, ZeroDivisionError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def calibration(tags, stack_props):
    props = dict(stack_props)
    props.update(line.split('=', 1) for line in str(tags.get(270, '')).splitlines() if '=' in line)
    unit = MICROMETERS.get(props.get('unit', '').strip().casefold())
    xy_unit = {2: 25400, 3: 10000}.get(tags.get(296), unit)
    pixel_sizes = []
    for tag in (282, 283):
        density = positive(tags.get(tag))
        pixel_sizes.append(format(xy_unit / density, '.8g') if xy_unit and density else '')
    x, y = pixel_sizes
    xy = x if x == y else f'{x or "?"} x {y or "?"}'
    dz = positive(props.get('spacing'))
    z = format(dz * unit, '.8g') if dz and unit else ''
    return xy, z


def report(input_path, output_path, progress=None):
    rows = []
    with ZipFile(input_path) as archive:
        entries = []
        for entry in archive.infolist():
            name = PurePosixPath(entry.filename)
            if name.suffix.lower() in ('.tif', '.tiff') and not any(p.startswith('.') or p == '__MACOSX' for p in name.parts):
                entries.append(entry)
        pages_total = 0
        if progress is not None:
            for entry in entries:
                with archive.open(entry) as stream, Image.open(stream) as image:
                    pages_total += image.n_frames
            progress.update(stage='inspecting_tiffs', files_total=len(entries), pages_total=pages_total,
                            files_done=0, pages_done=0)
        for file_index, entry in enumerate(entries):
            name = PurePosixPath(entry.filename)
            with archive.open(entry) as stream, Image.open(stream) as image:
                if image.format != 'TIFF':
                    raise ValueError(f'{name} is not a TIFF image.')
                props = dict(line.split('=', 1) for line in str(image.tag_v2.get(270, '')).splitlines() if '=' in line)
                first = file_plane(name.stem)
                for i in range(image.n_frames):
                    image.seek(i)
                    # In a multipage Z-stack the first page is plane 1 unless named explicitly.
                    plane = first + i if first is not None else (1 + i if image.n_frames > 1 else None)
                    xy, z = calibration(image.tag_v2, props)
                    rows.append((entry.filename, plane, xy, z))
                    if progress is not None:
                        progress.update(stage='inspecting_tiffs', pages_done=len(rows),
                                        files_done=file_index + int(i + 1 == image.n_frames),
                                        percent=99 * len(rows) // pages_total)
    if not rows:
        raise ValueError('No TIFF images found in the ZIP.')
    # Natural filename order groups timepoints and puts P2 before P10.
    rows.sort(key=lambda row: [int(s) if s.isdigit() else s.casefold() for s in re.split(r'(\d+)', row[0])])
    if output_path.suffix.lower() != '.csv' or output_path.resolve() == input_path.resolve():
        raise ValueError('Choose a separate .csv output file.')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['FileName', 'Plane', 'XY', 'Z'])
        writer.writerows(rows)
    print(f'Wrote {len(rows)} rows to {output_path}')
    unknown = sum(plane is None or not xy or '?' in xy or not z for _, plane, xy, z in rows)
    if unknown:
        print(f'{unknown} rows have unavailable values (blank or ?).', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='XY is µm/pixel (X x Y if unequal). Z is µm/plane. Multipage TIFFs are treated as Z-stacks.')
    parser.add_argument('input_zip', type=Path)
    parser.add_argument('output_csv', type=Path, nargs='?', help='Defaults to the ZIP path with a .csv extension.')
    parser.add_argument('--progress-file', type=Path, help='Atomic JSON inspection progress')
    args = parser.parse_args()
    output = args.output_csv or args.input_zip.with_suffix('.csv')
    if args.progress_file and args.progress_file.resolve() in {args.input_zip.resolve(), output.resolve()}:
        parser.error('Choose a progress file separate from the input and report')
    progress = StageProgress(args.progress_file) if args.progress_file else None
    try:
        report(args.input_zip, output, progress)
        if progress:
            progress.update(status='completed', stage='done', percent=100)
    except (BadZipFile, OSError, ValueError) as exc:
        if progress:
            progress.update(status='failed', error=str(exc))
        parser.exit(1, f'TIFF report failed: {exc}\n')


if __name__ == '__main__':
    main()
