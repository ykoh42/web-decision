# Browser example

Run the example with the published package from the repository root.

```sh
npm install --prefix examples/basic --no-save --ignore-scripts web-decision@0.10.0
npm --prefix examples/basic run dev -- --port 45140 --strictPort
```

Open `http://127.0.0.1:45140/` in a browser with WebGPU. Select a model, click **Load model**, then click **Decide**. The first download can be large. **Unload model** releases the session and keeps downloaded files in the browser cache.

The [package checks](../../.github/workflows/package-tests.yml) build the workspace package and install it here with `npm ci`.
