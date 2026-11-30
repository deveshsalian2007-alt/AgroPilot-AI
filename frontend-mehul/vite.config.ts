import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  // Relative asset paths so the built site works from any S3/CloudFront/Amplify path.
  base: "./",
  server: { port: 5173 },
  build: { chunkSizeWarningLimit: 1600 },
});
