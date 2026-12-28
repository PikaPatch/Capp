# Capp

Capp is the CWap job server. It uses Redis and Celery to run segmentation and analysis jobs. The CWWWap frontend and command-line clients use its HTTP API to submit TIFF uploads, track progress, and download results.

## Included tools

The NIfTI post-processing tools are bundled under `tools/`:

- `nii2gltf` exports labeled NIfTI volumes as glTF scenes.
- `nii2NucLoc` finds nucleus locations in a pseudo-nucleus NIfTI volume.
- `nii212` calculates per-cell shape descriptors, volume, and surface area.
- `nii2Con` exports CTransformer contact surfaces and tables.
- `nii2ConCMap` calculates CMap contact areas.
- `niiFilter` removes selected labels from a segmentation.

Python environments, checkpoints, uploaded data, and job outputs are installed or supplied separately. They are excluded from Git.

## Install Capp dependencies

Use Python 3.11. The following commands start Redis with Docker Compose and launch the Capp backend.

```sh
./setup.sh
docker compose up -d redis
./serve.sh
```

The API reference is at `http://127.0.0.1:8011/docs`. `serve.sh` runs the API and one Celery worker. To launch the separate CWap website from the full workspace, run `./CWWWap/serve.sh` and open `http://127.0.0.1:5175`.

If you kept the former Capp web client, set `CAPP_LEGACY_WEB_DIR` to its absolute directory before starting `serve.sh`. The directory must contain `dist/index.html` and `node_modules/.bin/vite`. Capp will also serve that client at `http://127.0.0.1:5173`. Leave the variable unset for a backend-only installation.

## Segmentation models

CMap, CTransformer, CShaper, EmbSAM, and m2nGAN remain separate model repositories. Capp expects them as sibling folders next to this repository, with their required model environments and checkpoints installed according to each project's instructions. Clone the CWap forks where available. For example

```sh
git clone https://github.com/PikaPatch/CMap-CWap.git ../CMap
git clone https://github.com/PikaPatch/CTransformer-CWap.git ../CTransformer
git clone https://github.com/PikaPatch/CShaper-CWap.git ../CShaper
git clone https://github.com/PikaPatch/EmbSAM-CWap.git ../EmbSAM
git clone https://github.com/chiellini/m2nGAN.git ../m2nGAN
```

Model checkpoints and example image data are not stored here. Capp job data defaults to `../Data`; set `CAPP_DATA` to choose another persistent location.

## Redis and local development

`compose.yaml` runs Redis on localhost port `6381` with a persistent Docker volume. The launcher can also use a local Redis server configured by `Redis/capp.conf`.
