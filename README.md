# Capp

Capp is the CWap job server and web interface. It uses Redis and Celery to manage uploaded TIFF jobs, runs the selected segmentation method, and exposes job progress and results to the React client.

## Included tools

The NIfTI post-processing tools are bundled under `tools/`:

- `nii2gltf` exports labeled NIfTI volumes as glTF scenes.
- `nii2NucLoc` finds nucleus locations in a pseudo-nucleus NIfTI volume.
- `nii212` calculates per-cell shape descriptors, volume, and surface area.
- `nii2Con` exports CTransformer contact surfaces and tables.
- `nii2ConCMap` calculates CMap contact areas.
- `niiFilter` removes selected labels from a segmentation.

Python environments, Node packages, checkpoints, uploaded data, and job outputs are installed or supplied separately. They are excluded from Git.

## Install Capp dependencies

Use Python 3.11, Node.js with npm, and Docker with the Compose plugin.

```sh
./setup.sh
docker compose up -d redis
./serve.sh
```

Open `http://127.0.0.1:5173` for the web interface and `http://127.0.0.1:8011/docs` for the API. `serve.sh` runs the API, one Celery worker, and the built web client. Redis runs in its own Compose service.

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

For Vite development mode, run Capp with `./serve.sh`, then start `npm run dev` from `web/`.
