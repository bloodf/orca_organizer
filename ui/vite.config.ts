import { defineConfig } from 'vitest/config';
import vue from '@vitejs/plugin-vue';
import tailwindcss from '@tailwindcss/vite';
import { viteSingleFile } from 'vite-plugin-singlefile';

export default defineConfig({
  // tailwindcss() compiles the foundation's base.css, in unit tests too (Vitest shares this file).
  plugins: [tailwindcss(), vue(), viteSingleFile()],
  define: { __VUE_OPTIONS_API__: false, __VUE_PROD_DEVTOOLS__: false, __VUE_PROD_HYDRATION_MISMATCH_DETAILS__: false },
  // The shared components are imported through their index, which also names the ones this page never uses: their styles are
  // side effects, so without this every shared component's CSS would ship. Unused ones (and unused primitives) are dropped.
  // cssTarget is Tailwind CSS 4's floor: with safari14 for CSS, logical properties would be rewritten into :lang() pairs.
  build: { target: 'safari14', cssTarget: ['chrome111', 'safari16.4'], outDir: 'dist', emptyOutDir: true, modulePreload: { polyfill: false }, rollupOptions: { treeshake: { moduleSideEffects: (id) => !/\/ui-foundation\/src\/(?:components|ui)\/[^/?]+\.vue$/.test(id) } } },
  test: {
    environment: 'jsdom',
    include: ['tests/**/*.test.ts'],
    setupFiles: ['tests/setup.ts'],
    restoreMocks: true,
    coverage: {
      provider: 'v8',
      include: ['src/**'],
      exclude: ['src/main.ts'], // bootstrap only: exercised by scripts/verify-browser.mjs against the production page
      thresholds: { statements: 80, branches: 80, functions: 80, lines: 80 },
    },
    // The primitives must share the app's Vue instance, or template refs and hooks of their components never connect.
    server: { deps: { inline: [/reka-ui/, /@orca-plugins\/ui-foundation/] } },
  },
});
