// Health-worker page. `npm run build` writes the static page the Python server serves at /.
// The build output is committed: start.bat and the Dockerfile never run npm.
import react from "@vitejs/plugin-react";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const API = process.env.API ?? "http://127.0.0.1:8600"; // `python -m triage live --port 8600` while developing
const shared = fileURLToPath(new URL("../src/triage/live_static", import.meta.url));

export default defineConfig({
  plugins: [react()],
  base: "/static/hw/",
  resolve: { alias: { "@static": shared } }, // page logic and text shared with the Node tests
  build: { outDir: "../src/triage/live_static/hw", emptyOutDir: true, assetsInlineLimit: 0 }, // CSP: no data: fonts or inline code
  server: {
    fs: { allow: [".."] },
    proxy: {
      "/api": { target: API, headers: { Origin: API } }, // the API refuses cross-origin POSTs
      "^/static/(?!hw/)": { target: API }, // Bangla font, microphone worklet
    },
  },
});
