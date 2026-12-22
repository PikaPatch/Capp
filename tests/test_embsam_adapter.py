import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import nibabel as nib
import numpy as np

from Capp.embsam_adapter import compose


class EmbSAMAdapterTests(unittest.TestCase):
    def test_compose_assigns_dense_ids_physical_grid_and_names(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            masks = root/'result'
            masks.mkdir()
            first = np.zeros((8, 8, 4), dtype=np.uint8)
            second = np.zeros_like(first)
            first[1:3, 1:3, 1:3] = 2
            second[5:7, 5:7, 1:3] = 19
            for name, values in [('ABala', first), ('ABalp', second)]:
                nib.save(nib.Nifti1Image(values, np.eye(4)), masks/f'Emb_030_{name}.nii.gz')
            output = root/'output/segCell.nii.gz'
            result = compose(masks, 'Emb_030_', output, root/'output/cells.json',
                             root/'output/geometry.json', (16, 16, 8), (.1, .1, .4))
            image = nib.load(output)
            labels = np.asanyarray(image.dataobj)
            self.assertEqual(result['cell_count'], 2)
            self.assertEqual(set(np.unique(labels)), {0, 1, 2})
            self.assertEqual(image.header.get_xyzt_units()[0], 'micron')
            np.testing.assert_allclose(image.header.get_zooms(), (.2, .2, .8))
            extension = json.loads(image.header.extensions[0].get_content())
            self.assertEqual(extension['cellNames'], {'1': 'ABala', '2': 'ABalp'})
            cells = json.loads((root/'output/cells.json').read_text())
            self.assertEqual([cell['name'] for cell in cells['cells']], ['ABala', 'ABalp'])
            geometry = json.loads((root/'output/geometry.json').read_text())
            self.assertEqual(geometry['overlapVoxelCount'], 0)

    def test_overlapping_masks_are_assigned_to_nearest_trace_point(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            masks = root/'result'
            masks.mkdir()
            data = np.zeros((4, 4, 4), dtype=np.uint8)
            data[1:3, 1:3, 1:3] = 1
            for name in ('ABa', 'ABp'):
                nib.save(nib.Nifti1Image(data, np.eye(4)), masks/f'Emb_030_{name}.nii.gz')
            tracing = root/'tracing.csv'
            tracing.write_text('cell,time,x,y,z\nABa,30,1,1,1\nABp,30,2,2,2\n')
            result = compose(masks, 'Emb_030_', root/'segCell.nii.gz', root/'cells.json',
                             root/'geometry.json', (4, 4, 4), (.1, .1, .4), tracing, 30)
            labels = np.asanyarray(nib.load(root/'segCell.nii.gz').dataobj)
            self.assertEqual(set(np.unique(labels)), {0, 1, 2})
            self.assertEqual(result['overlap_voxel_count'], 8)
            self.assertEqual(labels[1, 1, 1], 1)
            self.assertEqual(labels[2, 2, 2], 2)
            self.assertTrue(all(count > 0 for count in result['voxels'].values()))


if __name__ == '__main__':
    unittest.main()
