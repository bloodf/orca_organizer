# Organizer panel (Vue 3 + Tailwind CSS 4)

The panel of the Organizer tab and of the dock opened by the *Shape-Aware Arrange* Script is one Vue 3 app:
SFCs in `src/`, and the shared Orca UI foundation 6 (controls built on Reka UI in the shadcn-vue manner, components, icons) from the pinned `@orca-plugins/ui-foundation` dependency. Both entries load the same page.
The plugin is still ONE `.py` file: the build embeds the compiled single-file HTML in `../shape_arrange.py`
(`PANEL_HTML`, between the `# >>> PANEL_HTML` / `# <<< PANEL_HTML` markers). Nothing is read from sibling files
at run time, nothing is downloaded, and the page needs no `unsafe-eval` (templates are compiled ahead of time).

| Path | What |
|---|---|
| `src/App.vue`, `src/components/*.vue` | app bar, notices, form, job card, status banners, saved copy, first-run panel |
| `../assets/orca_organizer-mark-40.png` | Organizer tab icon, also inlined in the panel header |
| `src/assets/organizer-plate.webp` | the first-run illustration (copied from ui-foundation `assets/illustrations/`) |
| `src/store.ts` | all reactive state, polling, focus requests; the plugin owns the job, the page only shows it |
| `src/messages.ts`, `src/messages.<lang>.ts`, `src/status.ts` | strings in en, pt-BR, es, de, zh-CN, pl and ru (language detection, number and plural rules), structured `msg` to text lines |
| `src/protocol.ts`, `src/hostTheme.ts` | message types and the host bridge; light/dark detection |
| `@orca-plugins/ui-foundation` | shared UI foundation of [bloodf/orca-ui-foundation](https://github.com/bloodf/orca-ui-foundation), pinned to tag `v6.1.0` in `package.json` |
| `tests/` | vitest + jsdom component tests (`panel`, `messages`, `languages`, `english-parity`, `theme`) |
| `scripts/embed.mjs` | embeds `dist/index.html` into `shape_arrange.py` (`--check` for CI) |
| `scripts/verify-browser.mjs` | production page under CSP in headless Chrome with a MOCK host bridge, screenshots |

## Build and regenerate

```sh
cd ui
npm ci --ignore-scripts
npm run build          # vue-tsc, vite build -> dist/index.html, embed into ../shape_arrange.py
npm test               # component tests
npm run check:embedded # CI: rebuild and fail if shape_arrange.py is stale
```

After changing wording in Python (`ERRORS_EN`, `OPEN_EN`, summaries), run
`uv run --with numpy --with pillow python tests/test_panel_js.py --write-fixtures` and update `src/messages.ts`; the
parity test fails until both match. A new or changed string goes into every language table: the type check fails on a
missing or extra key, `tests/messages.test.ts` on a dropped argument or a string left in English, and
`tests/languages.test.ts` on any state of the page that still shows an English sentence. Words shared with OrcaSlicer
(plate, bed, prime tower, print sequence) are taken from its own translation (`OrcaSlicer.mo` of that language). Run `node scripts/verify-browser.mjs --out <dir>` to refresh MOCK screenshots
(always with `--use-mock-keychain --password-store=basic`, already in the script).

`vite.config.ts` must keep `tailwindcss()` before `vue()` (without it the foundation's `base.css` is not compiled) and
`cssTarget: ['chrome111', 'safari16.4']`, Tailwind CSS 4's floor. The foundation's styles sit in cascade layers, so this
panel's own CSS beats every control whatever its specificity: keep rules that target `.oui-*` controls narrow.
`node_modules`, `dist` and `evidence` are not committed; the lockfile is. `shape_arrange.py` is committed with the
embedded page so that releases need only Python.

## Third-party code in the embedded page

Vue 3 (MIT), Reka UI (MIT), Tailwind CSS (MIT), clsx (MIT), tailwind-merge (MIT), Floating UI (MIT), VueUse (MIT), TanStack Virtual (MIT), aria-hidden (MIT), ohash (MIT), Lucide icons (ISC), Manrope font (OFL-1.1). Licenses: `node_modules/@orca-plugins/ui-foundation/licenses/`; `scripts/embed.mjs` copies them as comments into the `PANEL_HTML` block of
`../shape_arrange.py`, so they ship with the plugin file (`check:embedded` fails if they are stale). Dev tools
(Vite, vitest, jsdom, TypeScript) are not shipped.
