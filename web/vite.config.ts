/// <reference types="vitest/config" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // `stovewatch watch` serves the API on :8080
    proxy: { "/api": { target: process.env.STOVEWATCH_API ?? "http://127.0.0.1:8080" } },
  },
  build: { outDir: "dist", emptyOutDir: true },
  test: { environment: "node" },
});
