"""Subprocess-only checks. Execute with the scientific environment for the stage."""
import argparse
import csv
import math
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

CAPP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CAPP))
from controller.files import read_json, write_json


def effective_segmentation_path(job):
    corrected = job / 'output/segCell.Cor.nii.gz'
    return corrected if corrected.is_file() else job / 'output/segCell.nii.gz'


def inspect(job, manifest):
    from PIL import Image
    from tiff_stack import FRAME_NAME, select_stack
    trace = None
    if manifest.get('method', 'CMap') in ('CMap', 'EmbSAM'):
        from run_cmap import read_trace
        trace = read_trace(job / 'input/tracing.csv')
    with ZipFile(job / 'input/membrane.zip') as archive:
        time, entries = select_stack(archive, trace, manifest['requested_timepoint'])
        members = {e.filename for e in entries}
        if len(members) != len(entries):
            raise ValueError('Duplicate TIFF member names')
        shape = None
        pages = 0
        for entry in entries:
            with archive.open(entry) as stream, Image.open(stream) as image:
                if len(entries) > 1 and image.n_frames != 1:
                    raise ValueError('Multiple multipage TIFF stacks at one timepoint')
                for i in range(image.n_frames):
                    image.seek(i)
                    if shape and shape != image.size:
                        raise ValueError(f'Inconsistent TIFF dimensions in {entry.filename}')
                    if image.mode not in ('L', 'I', 'F', 'I;16', 'I;16B', 'I;16L'):
                        raise ValueError('Expected numeric grayscale TIFF planes')
                    shape = image.size
                    pages += 1
    if pages < 2:
        raise ValueError('A 3D membrane stack requires at least two planes')
    with (job / 'metadata/tiff_planes.csv').open(newline='') as f:
        records = [r for r in csv.DictReader(f) if r['FileName'] in members]
    planes = sorted(int(r['Plane']) for r in records if r['Plane'])
    if len(planes) != pages or planes[0] not in (0, 1) or planes != list(range(planes[0], planes[0]+pages)):
        raise ValueError('Missing, duplicate or ambiguous TIFF plane numbers')
    width, height = shape
    if trace is not None:
        selected = trace[trace.time == time]
        if selected.cell.duplicated().any() or selected.cell.eq('').any():
            raise ValueError('Cell names must be nonempty and unique for the selected timepoint')
        for row in selected.itertuples(index=False):
            x, y, z = map(float, (row.x, row.y, row.z))
            if not (0 <= x < width and 0 <= y < height and 1 <= z <= pages):
                raise ValueError(f'{row.cell}: trace coordinates outside selected stack')
    match = FRAME_NAME.fullmatch(PurePosixPath(entries[0].filename).stem)
    sample = manifest.get('sample') or (match['sample'] if match else None)
    if not sample:
        raise ValueError('Supply a sample name for TIFFs without an embryo identifier')
    issues = {}
    measured = {}
    anisotropic = False
    for field, column in [('xy_spacing_um', 'XY'), ('z_spacing_um', 'Z')]:
        values = []
        reasons = set()
        for row in records:
            value = row[column]
            if column == 'XY' and ' x ' in value and '?' not in value:
                anisotropic = True
                reasons.add('non-square XY pixels; upload a square-pixel resampling')
                continue
            try:
                number = float(value)
                if not math.isfinite(number) or number <= 0:
                    raise ValueError
                values.append(number)
            except ValueError:
                reasons.add('missing or invalid calibration')
        if values and not all(math.isclose(v, values[0], rel_tol=1e-6) for v in values):
            reasons.add('inconsistent values across selected planes')
        if reasons:
            issues[field] = sorted(reasons)
        else:
            measured[field] = values[0]
    return dict(timepoint=time, sample=sample, source_shape=[height,width,pages], plane_count=pages,
                trace_count=len(selected) if trace is not None else 0,
                measured=measured, calibration_issues=issues, anisotropic=anisotropic)


def check_nifti(job, m):
    import json
    import nibabel as nib
    import numpy as np
    img = nib.load(job / 'output/segCell.nii.gz')
    source = m['source_shape']
    xy, dz = m['xy_spacing_um'], m['z_spacing_um']
    spacing = [xy, xy, dz]
    if m.get('method') == 'EmbSAM':
        expected = tuple(m['embsam_data_shape'])
    else:
        expected = (source[0]//2, source[1]//2, int(source[2]*dz/(2*xy)))
    arr = np.asanyarray(img.dataobj)
    labels, counts = np.unique(arr, return_counts=True)
    info = json.loads(img.header.extensions[0].get_content())
    if (img.shape != expected or arr.dtype.kind not in 'ui' or labels.min() < 0 or labels.max() == 0
            or img.header.get_xyzt_units()[0] != 'micron'
            or not np.allclose(img.header.get_zooms(), np.array(source)*spacing/expected)
            or info['sourceShape'] != source or info['sourceSpacingUm'] != spacing or info['timepoint'] != m['timepoint']):
        raise ValueError('NIfTI shape, spacing, metadata or labels do not match the job')
    voxels = {str(i):int(n) for i,n in zip(labels,counts) if i>0}
    if m.get('method', 'CMap') in ('CMap', 'EmbSAM') and not voxels.keys() <= info['cellNames'].keys():
        raise ValueError('NIfTI contains unexpected cell labels')
    if m.get('method') in ('CTransformer', 'CShaper'):
        membrane = nib.load(job / 'output/segMemb.nii.gz')
        if membrane.shape != img.shape or not np.isfinite(np.asanyarray(membrane.dataobj)).all():
            raise ValueError('Membrane prediction must be finite and match the cell-label grid')
        expected_network = 'MDFNetBin' if m.get('method') == 'CTransformer' else 'CShaper'
        if info.get('method') != m.get('method') or info.get('network') != expected_network:
            raise ValueError(f'{m.get("method")} output is missing its model metadata')
    if m.get('method') == 'EmbSAM' and info.get('method') != 'EmbSAM':
        raise ValueError('EmbSAM output is missing its adapter metadata')
    return dict(shape=list(img.shape), cell_count=len(voxels), voxels=voxels)


def check_gltf(folder, m):
    import trimesh
    scene = trimesh.load(folder / 'aligned.gltf', force='scene', process=False)
    info = read_json(folder / 'model_info.json')
    locations = read_json(folder / 'locations.json')
    n = m['nifti']['cell_count']
    if (len(scene.geometry) != n or info['cellCount'] != n or len(locations) != n
            or {str(c['segmentationLabel']):c['voxelCount'] for c in locations} != m['nifti']['voxels']
            or info['sample'] != m['sample'] or info['timepoint'] != m['timepoint']
            or info['method'] != m.get('method', 'CMap')
            or info['inputShapeIJK'] != m['nifti']['shape'] or info['sourceShapeIJK'] != m['source_shape']
            or info['sourceVoxelSizeUmIJK'] != [m['xy_spacing_um'],m['xy_spacing_um'],m['z_spacing_um']]
            or info['coordinateSpace'] != 'voxel' or info['scalingApplied'] is not False):
        raise ValueError('glTF scene, labels or geometry metadata do not match the validated NIfTI')
    return dict(mesh_count=n)


def check_contacts(folder, m, job=None):
    import nibabel as nib
    import numpy as np
    import trimesh
    info = read_json(folder / 'model_info.json')
    pairs = read_json(folder / 'contact_pairs.json')
    with (folder / 'contact_pairs.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    segmentation = effective_segmentation_path(job) if job is not None else None
    if segmentation is not None:
        segmentation_image = nib.load(segmentation)
        segmentation_values = np.asanyarray(segmentation_image.dataobj)
        shape = list(segmentation_image.shape)
        expected_voxels = {
            str(label): int(count)
            for label, count in zip(*np.unique(segmentation_values, return_counts=True))
            if label > 0
        }
    else:
        shape = m['nifti']['shape']
        expected_voxels = m['nifti']['voxels']
    spacing = np.array(m['source_shape']) * [m['xy_spacing_um'], m['xy_spacing_um'], m['z_spacing_um']] / shape
    scene = trimesh.load(folder / 'contacts.gltf', force='scene', process=False)
    if (info['inputShapeIJK'] != shape or not np.allclose(info['voxelSpacingUmIJK'], spacing)
            or info['contactPairCount'] != len(pairs) or len(scene.geometry) != len(pairs)
            or len(rows) != len(pairs)):
        raise ValueError('Contact scene, pair tables or spacing do not match the job')
    corrected_info_path = folder.parent / 'gltf.Cor/model_info.json'
    original_info_path = folder.parent / 'gltf/model_info.json'
    cell_info_path = corrected_info_path if corrected_info_path.is_file() else original_info_path
    cell_info = read_json(cell_info_path) if cell_info_path.is_file() else None
    if cell_info and (info['orientationMatrix'] != cell_info['orientationMatrix']
                      or info['centerVolume'] != cell_info['centerVolume']):
        raise ValueError('Contact and cell meshes must use the same orientation and centering')
    cache_pairs = cache_offsets = cache_indices = None
    cache_info = m.get('contact_cache')
    if cache_info and job is not None:
        sys.path.insert(0, str(CAPP.parent / 'CTransformer'))
        from contact_measurement import load_contact_cache, segmentation_checksum
        cache_path = job / cache_info['path']
        cache_pairs, cache_offsets, cache_indices = load_contact_cache(
            cache_path, shape, segmentation_checksum(segmentation))
        if len(cache_pairs) != len(pairs):
            raise ValueError('Contact rows do not match the cached pair masks')
    union_flat = np.zeros(int(np.prod(shape)), dtype=bool)
    ids_flat = np.zeros(int(np.prod(shape)), dtype=np.uint16)
    multiplicity_flat = np.zeros(int(np.prod(shape)), dtype=np.uint16)
    for index, pair in enumerate(pairs, start=1):
        if (pair['pairId'] != index or str(pair['labelA']) not in expected_voxels
                or str(pair['labelB']) not in expected_voxels or pair['labelA'] >= pair['labelB']
                or rows[index-1]['pairId'] != str(index)
                or int(rows[index-1]['contactVoxels']) != pair['contactVoxels']):
            raise ValueError('Invalid contact pair identifiers or labels')
        if cache_pairs is not None and tuple(map(int, cache_pairs[index-1])) != (pair['labelA'], pair['labelB']):
            raise ValueError('Contact pair labels differ from the cached CTransformer masks')
        path = (folder / pair['maskFile']).resolve()
        if path.parent != (folder/'pair_masks').resolve():
            raise ValueError('Contact mask path must be inside pair_masks')
        image = nib.load(path)
        if (not path.is_file() or image.shape != tuple(shape)
                or image.header.get_data_dtype() != np.dtype(np.uint8)
                or not np.allclose(image.header.get_zooms(), spacing)):
            raise ValueError('Contact mask file, shape, spacing or dtype mismatch')
        if cache_pairs is not None:
            start, end = cache_offsets[index-1:index+1]
            flat_indices = cache_indices[start:end]
            if len(flat_indices) != pair['contactVoxels']:
                raise ValueError('Contact mask voxel count differs from the cached mask')
            multiplicity_flat[flat_indices] += 1
            existing = ids_flat[flat_indices] != 0
            ids_flat[flat_indices] = index
            ids_flat[flat_indices[existing]] = info['overlapId']
            union_flat[flat_indices] = True
        else:
            mask = np.asanyarray(image.dataobj)
            if (not np.all((mask == 0) | (mask == 1))
                    or np.count_nonzero(mask) != pair['contactVoxels']):
                raise ValueError('Contact mask voxel values or count mismatch')
            mask = mask.astype(bool)
            multiplicity_flat.reshape(shape)[mask] += 1
            ids_flat.reshape(shape)[mask] = index
            union_flat.reshape(shape)[mask] = True
        expected_area = pair['contactVoxels'] * 1.2031 * spacing[0] * spacing[1]
        if not np.isclose(pair['approximateContactAreaUm2'], expected_area):
            raise ValueError('Contact area differs from the recorded spacing')
    union = union_flat.reshape(shape)
    ids = ids_flat.reshape(shape)
    overlap = multiplicity_flat.reshape(shape) > 1
    ids[overlap] = info['overlapId']
    for filename, expected in [('contact_voxels_union.nii.gz', union),
                               ('overlapping_contact_voxels.nii.gz', overlap),
                               ('contact_pair_ids.nii.gz', ids)]:
        image = nib.load(folder / filename)
        if (list(image.shape) != shape or not np.allclose(image.header.get_zooms(), spacing)
                or not np.array_equal(np.asanyarray(image.dataobj), expected)):
            raise ValueError(f'Contact aggregate mismatch in {filename}')
    if (np.count_nonzero(union) != info['contactVoxelUnionCount']
            or np.count_nonzero(overlap) != info['overlappingContactVoxelCount']):
        raise ValueError('Contact summary voxel counts mismatch')
    return dict(contact_pair_count=len(pairs), contact_voxel_count=int(np.count_nonzero(union)),
                cell_count=len(expected_voxels))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['metadata','cmap','embsam','ctransformer','cshaper','gltf','contacts'])
    parser.add_argument('job', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('--folder', type=Path)
    args = parser.parse_args()
    m = read_json(args.job / 'metadata/job.json')
    if args.stage == 'metadata':
        result = inspect(args.job, m)
    elif args.stage in ('cmap', 'embsam', 'ctransformer', 'cshaper'):
        result = check_nifti(args.job, m)
    elif args.stage == 'contacts':
        result = check_contacts(args.folder, m, args.job)
    else:
        result = check_gltf(args.folder, m)
    write_json(args.result, result)
