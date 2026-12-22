import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_embsam import run


class EmbSAMRunnerTests(unittest.TestCase):
    def test_runner_stages_selected_planes_and_records_outputs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            upload = root / 'membrane.zip'
            with ZipFile(upload, 'w') as archive:
                for plane in range(1, 5):
                    image_bytes = io.BytesIO()
                    Image.new('L', (10, 8), color=plane * 20).save(image_bytes, format='TIFF')
                    archive.writestr(f'Example-T030-P{plane:02d}.tif', image_bytes.getvalue())
            tracing = root / 'tracing.csv'
            tracing.write_text('cell,time,x,y,z\nABa,30,2,1,1\nABp,30,7,7,3\n')
            embsam = root / 'EmbSAM'
            embsam.mkdir()
            (embsam / 'model_parameters').mkdir()
            (embsam / 'model_parameters/sam_vit_b_01ec64.pth').write_bytes(b'checkpoint')
            (embsam / 'EmbSAM.py').write_text('''
import argparse
import ast
import json
from pathlib import Path
import nibabel as nib
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--config_file', required=True)
parser.add_argument('--nii_path', required=True)
parser.add_argument('--opdir', required=True)
parser.add_argument('--stage-record', required=True)
parser.add_argument('--progress-file', required=True)
parser.add_argument('--device')
args = parser.parse_args()
config = dict(line.split('=', 1) for line in Path(args.config_file).read_text().splitlines())
rootname = config['rootname']
timepoint = ast.literal_eval(config['time_point'])[0]
shape = ast.literal_eval(config['data_shape'])
result = Path(args.opdir) / 'result' / f'{rootname}{timepoint:03d}'
result.mkdir(parents=True)
for name, region in [('ABa', (slice(0, 2), slice(None), slice(None))),
                     ('ABp', (slice(2, None), slice(None), slice(None)))]:
    mask = np.zeros(shape, dtype=np.uint8)
    mask[region] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), result / f'{rootname}{timepoint:03d}_{name}.nii.gz')
functions = [{'name': name, 'status': 'completed', 'elapsed_seconds': 0.01} for name in (
    'EmbSAM.denoise_pipeline', 'EmbSAM.boundary_localization_pipeline',
    'EmbSAM.load_model', 'EmbSAM.segment_anything')]
Path(args.stage_record).write_text(json.dumps({'status': 'completed', 'functions': functions}))
Path(args.progress_file).write_text(json.dumps({'status': 'completed', 'percent': 90}))
''')
            work = root / 'intermediate/embsam'
            output = root / 'output'
            args = type('Arguments', (), {
                'work_dir': work,
                'membrane_zip': upload,
                'tracing_csv': tracing,
                'rootname': 'Example_',
                'timepoint': 30,
                'source_shape': (8, 10, 4),
                'spacing_um': (0.1, 0.1, 0.4),
                'data_shape': '4,5,4',
                'device': 'cpu',
                'embsam': embsam,
                'python': Path(sys.executable),
                'progress_file': root / 'progress/embsam.json',
                'log': root / 'logs/embsam.log',
                'output_embsam': output / 'EmbSAM',
                'segmentation': output / 'segCell.nii.gz',
                'cells_json': output / 'cells.json',
                'geometry_json': output / 'geometry.json',
            })()
            args.log.parent.mkdir(parents=True, exist_ok=True)

            run(args)

            execution = json.loads((work / 'embsam_execution.json').read_text())
            self.assertEqual(execution['status'], 'completed')
            self.assertEqual(execution['result']['cell_count'], 2)
            self.assertEqual(execution['result']['mask_count'], 2)
            self.assertIn('sam_vit_b_01ec64.pth', execution['parameters']['checkpoint_sha256'])
            self.assertTrue((work / 'raw_tiff/Example_030_p01.tif').is_file())
            self.assertEqual(len(execution['outputs']), 5)
            self.assertTrue((output / 'segCell.nii.gz').is_file())
            progress = json.loads(args.progress_file.read_text())
            self.assertEqual(progress['status'], 'completed')


if __name__ == '__main__':
    unittest.main()
