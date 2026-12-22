# Capp web interface

This React client submits TIFF jobs to Capp, shows the live job stage and progress, and loads the completed cell model from `output/gltf/aligned.gltf` in an interactive viewer.

## Run locally

Start Capp first from the CWap directory.

```sh
./Capp/serve.sh
```

Install the web dependencies and start Vite. Node.js 20 or newer is recommended.

```sh
cd Capp/web
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite development server proxies `/api` to Capp at `http://127.0.0.1:8011`.

For a separately hosted build, set `VITE_CAPP_API` to the Capp API URL before `npm run build`. Add that frontend origin to `CAPP_WEB_ORIGINS`, separated by commas, when starting Capp.
