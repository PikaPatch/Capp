#!/usr/bin/env python3
"""Build or reuse CTransformer contact masks, then export CSV, glTF and NIfTI files."""

from pathlib import Path
import sys
from zipfile import BadZipFile

CAPP = Path(__file__).resolve().parents[2]
ROOT = CAPP.parent
sys.path.insert(0, str(CAPP))
sys.path.insert(0, str(CAPP / 'tools'))
sys.path.insert(0, str(ROOT / 'CTransformer'))
sys.path.insert(0, str(ROOT))
from nii2Con import export_contacts
from CTransformer.precompute_contact_masks import precompute_contact_masks
from contact_measurement import load_contact_cache, segmentation_checksum
from controller.files import checksum


def cache_matches(args, shape):
    cache = args.contact_cache
    if not cache.is_file():
        return False
    if args.cache_sha256 and checksum(cache) != args.cache_sha256:
        return False
    try:
        load_contact_cache(cache, shape, segmentation_checksum(args.segmentation))
    except (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, BadZipFile) as error:
        print(f'Rebuilding contact cache: {error}', flush=True)
        return False
    return True


def run_contacts(args, progress=None):
    cache = args.contact_cache
    if (cache.suffix != '.npz' or cache in (args.segmentation, args.output, args.names_csv)):
        raise ValueError('Contact cache requires a separate .npz file')
    if progress:
        progress.update(stage='checking_contact_cache', percent=0)
    segmentation_data = export_contacts.load_labels(args.segmentation)
    labels = segmentation_data[1]
    reused = cache_matches(args, labels.shape)
    if reused:
        print(f'Reusing contact masks from {cache}', flush=True)
    else:
        precompute_contact_masks(labels, args.segmentation, cache, progress)
    if progress:
        progress.update(stage='loading_contact_cache', percent=50,
                        cache_reused=reused, cache_sha256=checksum(cache))
    return export_contacts.export(args, progress, segmentation_data=segmentation_data)


def main():
    parser = export_contacts.contact_parser(
        cache_help='Read or create a sparse mask cache (defaults to OUTPUT/contact_voxel_cache.npz)')
    parser.description = __doc__
    parser.add_argument('--cache-sha256', help='Rebuild a cache that differs from this saved checksum')
    args = parser.parse_args()
    args.segmentation = args.segmentation.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if args.names_csv:
        args.names_csv = args.names_csv.expanduser().resolve()
    args.contact_cache = (args.contact_cache or args.output / 'contact_voxel_cache.npz').expanduser().resolve()
    return export_contacts.run_cli(args, run_contacts)


if __name__ == '__main__':
    raise SystemExit(main())
