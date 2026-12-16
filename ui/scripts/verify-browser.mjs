// Exercises the PRODUCTION page (dist/index.html, the same bytes embedded in shape_arrange.py) in an owned
// headless Chrome, under the strict CSP, against a MOCK of the host bridge. Real-time CDP (virtual time breaks
// requestAnimationFrame transitions). Writes MOCK screenshots and measurements into --out.
//
//   node scripts/verify-browser.mjs --out /path/to/evidence [--chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
//   ... --only 'done-light-de-dock280|idle-.*-zh-CN'   draws only the screenshots whose name matches (while working on one)
//
// Every state is drawn in the seven languages (en, pt-BR, es, de, zh-CN, pl, ru), light and dark, at the dock and tab sizes.
// Not Orca: no real WebView, theme, app_info() language, clipboard permission or plugin. Those stay with the user.
import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import assert from 'node:assert/strict';
import { launch } from '@orca-plugins/ui-foundation/testing/chrome.mjs';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const out = resolve(opt('--out', join(root, 'evidence')));
const only = new RegExp(opt('--only', ''));
const chromePath = opt('--chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome');
await mkdir(out, { recursive: true });

// ---- the artifact under test, and proof that it is the embedded one
const html = await readFile(join(root, 'dist', 'index.html'));
const sha = createHash('sha256').update(html).digest('hex');
const py = await readFile(join(root, '..', 'shape_arrange.py'), 'utf8');
assert.equal(/PANEL_HTML_SHA256 = "([0-9a-f]{64})"/.exec(py)[1], sha, 'dist/index.html is not the embedded page: run npm run build');

const CSP = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; font-src data:; connect-src 'none'";
const requests = [];
const server = createServer((req, res) => {
  requests.push(req.url);
  if (req.url.split('?')[0] === '/panel.html') {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8', 'content-security-policy': CSP });
    res.end(html);
  } else { res.writeHead(404); res.end('no'); }
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/panel.html`;

// ---- owned Chrome: the foundation's shared launcher (one browser, at most 4 on the machine, cleanup on any exit)
if (args.includes('--chrome')) process.env.CHROME = chromePath;
const chrome = await launch();
const delay = (ms) => new Promise((r) => setTimeout(r, ms));
const notes = [];
try {
  const { call, evaluate, events } = await chrome.newPage();   // Page and Runtime already enabled
  await call('Log.enable'); await call('Network.enable');

  // The mock host bridge: what Orca injects. Posts are recorded, messages are delivered by the driver.
  await call('Page.addScriptToEvaluateOnNewDocument', { source: `
    window.__posts = []; window.__violations = [];
    window.__bindings = 0;
    window.__bind = () => { window.orca = {
      postMessage: (m) => window.__posts.push(m), onMessage: (f) => { window.__bindings++; window.__deliver = f; }
    }; };
    if (location.hash !== '#late') window.__bind();
    document.addEventListener('securitypolicyviolation', (e) => window.__violations.push(e.violatedDirective + ' ' + e.blockedURI));` });

  async function open({ theme, width, height = 360, scale = 1, language = 'en-US', reducedMotion = false }) {
    await call('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: scale, mobile: false });
    // Headless Chrome reports no focus: timed toasts (foundation 4.2.1) count down only in a focused page.
    await call('Emulation.setFocusEmulationEnabled', { enabled: true });
    await call('Emulation.setEmulatedMedia', { features: [{ name: 'prefers-color-scheme', value: theme }, { name: 'prefers-reduced-motion', value: reducedMotion ? 'reduce' : 'no-preference' }] });
    await call('Emulation.setUserAgentOverride', { userAgent: await evaluate('navigator.userAgent'), acceptLanguage: language });
    await call('Page.navigate', { url: url + `?${Date.now()}` });
    for (let i = 0; i < 200; i++) { if (await evaluate('!!window.__deliver && !!document.querySelector("#go")').catch(() => false)) break; await delay(25); }
    assert(await evaluate('!!window.__deliver'), 'page did not register its bridge handler');
  }
  const deliver = (m) => evaluate(`window.__deliver(${JSON.stringify(m)}); new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))`);
  const posts = () => evaluate('window.__posts.splice(0)');
  const active = () => evaluate('(document.activeElement && (document.activeElement.id || (document.activeElement.tagName === "SUMMARY" ? document.activeElement.parentElement.id : "") || (document.activeElement.dataset.test === "saved-open" ? "open" : ""))) || (document.activeElement === document.body ? "body" : document.activeElement.tagName)');

  // ---- measurements
  const MEASURE = `(() => {
    const doc = document.documentElement;
    const rgb = (c) => { const m = /rgba?\\(([^)]+)\\)/.exec(c); if (!m) return null; const p = m[1].split(/[ ,\\/]+/).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] == null ? 1 : p[3] }; };
    const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= .03928 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4); }; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
    const over = (top, below) => ({ r: top.r * top.a + below.r * (1 - top.a), g: top.g * top.a + below.g * (1 - top.a), b: top.b * top.a + below.b * (1 - top.a), a: 1 });
    const background = (el) => { const stack = []; for (let e = el; e; e = e.parentElement) { const c = rgb(getComputedStyle(e).backgroundColor); if (c && c.a > 0) { stack.push(c); if (c.a === 1) break; } } let base = { r: 255, g: 255, b: 255, a: 1 }; if (!stack.length || stack[stack.length - 1].a < 1) base = rgb(getComputedStyle(document.body).backgroundColor) || base; return stack.reduceRight((acc, c) => over(c, acc), base); };
    const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + .05) / (y + .05); };
    const text = [...document.querySelectorAll('body *')].filter((el) => [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim()) && el.getClientRects().length);
    const low = [];
    for (const el of text) { const cs = getComputedStyle(el); const fg = rgb(cs.color); const bg = background(el); const r = ratio(over(fg, bg), bg); const size = parseFloat(cs.fontSize); const large = size >= 24 || (size >= 18.66 && +cs.fontWeight >= 700); if (r < (large ? 3 : 4.5)) low.push({ el: el.id || el.className || el.tagName, ratio: +r.toFixed(2), text: el.textContent.trim().slice(0, 30) }); }
    const offenders = [...document.querySelectorAll('body *')].filter((el) => { const r = el.getBoundingClientRect(); return el.getClientRects().length && (r.right > doc.clientWidth + 0.5 || r.left < -0.5) && !el.closest('[data-oui-overlay="select"]'); }).slice(0, 6).map((el) => (el.id || el.className || el.tagName) + ':' + Math.round(el.getBoundingClientRect().right));
    const go = document.querySelector('#go'); const gcs = go && getComputedStyle(go);
    const sizes = [...new Set(text.map((el) => getComputedStyle(el).fontSize))].sort();
    const tooSmall = text.filter((el) => parseFloat(getComputedStyle(el).fontSize) < 12).map((el) => el.id || el.className);
    return { viewport: innerWidth + 'x' + innerHeight, dpr: devicePixelRatio, scrollWidth: doc.scrollWidth, clientWidth: doc.clientWidth,
      horizontalOverflow: doc.scrollWidth > doc.clientWidth + 0.5, offenders, domNodes: document.querySelectorAll('*').length,
      theme: doc.dataset.orcaUiTheme, lang: doc.lang, title: document.title, fontFamily: getComputedStyle(document.body).fontFamily,
      fontSizes: sizes, textBelow12px: tooSmall, lowContrast: low,
      goFont: gcs && gcs.fontSize, goRadius: gcs && gcs.borderRadius, goBg: gcs && gcs.backgroundColor, goColor: gcs && gcs.color, goHeight: go && Math.round(go.getBoundingClientRect().height),
      transitionOnGo: gcs && gcs.transitionDuration, violations: window.__violations.slice(),
      // what the user sees without scrolling: bottom edge of each action, and of the progress bar, against the viewport
      fold: Object.fromEntries(['#go', '#fill', '#cancel', '[data-test="saved-open"]', '#again', '#foot', '[role=progressbar]'].map((sel) => { const el = document.querySelector(sel); return [sel, el && el.getClientRects().length ? Math.round(el.getBoundingClientRect().bottom) : null]; })),
      // One scroll owner per view, and here that is the page: the panel has no list long enough to earn its own scroll. Any
      // element that scrolls (overflow auto/scroll, content taller or wider than its box) is listed, with the scrolling
      // ancestors (or the page) it sits in. Popovers and menus are their own bounded scrollers and are skipped.
      nestedScroll: (() => {
        const scrolls = (el) => { const cs = getComputedStyle(el); const s = (v) => v === 'auto' || v === 'scroll';
          return (s(cs.overflowY) && el.scrollHeight > el.clientHeight + 1) || (s(cs.overflowX) && el.scrollWidth > el.clientWidth + 1); };
        const pageScrolls = doc.scrollHeight > doc.clientHeight + 1 || doc.scrollWidth > doc.clientWidth + 1;
        const key = (el) => el.id || (typeof el.className === 'string' && el.className.split(' ')[0]) || el.tagName;
        return [...document.querySelectorAll('body *')].filter((el) => el.getClientRects().length && !el.closest('[data-oui-overlay]:not([data-oui-overlay="dialog"]), .oui-hint-bubble, [role=menu], [role=listbox], [role=dialog]') && scrolls(el))
          .map((el) => { const up = []; for (let e = el.parentElement; e && e !== document.body; e = e.parentElement) if (scrolls(e)) up.push(key(e)); if (pageScrolls) up.push('page'); return key(el) + (up.length ? ' in ' + up.join(' < ') : ' (inner scroll)'); })
          .filter(Boolean);
      })(),
      clipped: [...document.querySelectorAll('.oui-btn')].filter((el) => el.getClientRects().length && el.scrollWidth > el.clientWidth + 1).map((el) => el.id || el.textContent.trim()),
      // text cut with an ellipsis or by its box, titled or not. Long names and paths are cut on purpose (they carry their full
      // text as a title) and English cuts them too; the summary fails only what a translation cuts and English shows whole.
      // A titled element also counts as cut in English when English cuts a box around it (cutTitled: its ancestors).
      ...(() => {
        const key = (el) => el.id || (typeof el.className === 'string' && el.className) || el.tagName;
        const els = [...document.querySelectorAll('body *')].filter((el) => { if (!el.getClientRects().length || el.closest('.oui-sr') || !el.textContent.trim()) return false; const cs = getComputedStyle(el); const hides = (v) => v === 'hidden' || v === 'clip';
          return (hides(cs.overflowX) && el.scrollWidth > el.clientWidth + 1) || (hides(cs.overflowY) && el.scrollHeight > el.clientHeight + 1); });
        const up = (el) => { const keys = []; for (let e = el.parentElement; e && e !== document.body; e = e.parentElement) keys.push(key(e)); return keys; };
        return { cut: [...new Set(els.map(key))].sort(), cutTitled: Object.fromEntries(els.filter((el) => el.hasAttribute('title')).map((el) => [key(el), up(el)])) };
      })() };
  })()`;

  // ---- scenarios (the host's real protocol, delivered by the driver)
  const longName = 'Benchy-with-a-really-long-project-file-name-to-check-wrapping';
  const longPath = '/example/user/Library/Application Support/OrcaSlicer/plugins/storage/' + longName + '-arranged-20261111-195500-1f3ffe.3mf';
  const ctx = (extra = {}) => ({ plate: 2, objects: 7, name: longName, problem: null, ...extra });
  const base = (lang) => ({ sync: true, selection: 'mock', lang, job: null, busy: false, stale: '', stale_ref: null, context: 'x' });
  const ref = { stem: longName, plate: 2 };
  const done = { ...ref, action: 'fill', code: 'done', placed: 7, added: 12, by_object: { 'Benchy-hull': 8, 'Cube': 4 }, limit: false, max: 300, tower: true, clearance: 12.5, keep: false, unplaced: ['Part A', 'Part B'], open: 'asked' };
  const S = {
    loading: async () => {},
    idle: async (l) => deliver({ ...base(l), ctx: ctx() }),
    empty: async (l) => deliver({ ...base(l), ctx: ctx({ objects: 0 }) }),
    unreadable: async (l) => deliver({ ...base(l), ctx: ctx({ plate: null, objects: null, name: null, problem: 'no project is open' }) }),
    stale: async (l) => deliver({ ...base(l), ctx: ctx({ plate: 1, name: 'Other' }), stale: 'x', stale_ref: { ...ref, action: 'arrange' }, job: 'j', text: 't', msg: done, path: longPath }),
    validation: async (l) => {  // real keyboard input: select the value, delete it, then press Arrange
      await S.idle(l);
      await evaluate('(() => { const i = document.querySelector("#spacing"); i.focus(); i.select(); })()');
      for (const type of ['keyDown', 'keyUp']) await call('Input.dispatchKeyEvent', { type, key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8 });
      await evaluate('document.querySelector("#go").focus()');
      for (const type of ['keyDown', 'keyUp']) await call('Input.dispatchKeyEvent', { type, key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
      await delay(150);
    },
    running: async (l) => { await S.idle(l); await deliver({ job: 'j1', start: true, busy: true, text: 'r', lang: l, msg: { ...ref, action: 'arrange', code: 'reading' } });
      await deliver({ job: 'j1', busy: true, text: 'p', msg: { ...ref, action: 'arrange', code: 'progress', phase: 'place', i: 6, n: 14, count: null, subject: 'Benchy-hull copy 6' } }); },
    runningFill: async (l) => { await S.idle(l); await deliver({ job: 'j1', start: true, busy: true, text: 'r', lang: l, msg: { ...ref, action: 'fill', code: 'reading' } });
      await deliver({ job: 'j1', busy: true, text: 'p', msg: { ...ref, action: 'fill', code: 'progress', phase: 'fill', i: 5, n: null, count: 5, subject: '' } }); },
    done: async (l) => { await S.running(l); await deliver({ job: 'j1', busy: false, done: true, path: longPath, text: 'd', msg: done }); },
    error: async (l) => { await S.idle(l); await deliver({ ...base(l), job: 'j2', error: true, text: 'e', msg: { ...ref, action: 'arrange', code: 'failed', cause: { code: 'plate_empty', plate: 2 }, detail: 'x' } }); },
    errorUnknown: async (l) => { await S.idle(l); await deliver({ ...base(l), job: 'j2', error: true, text: 'e', msg: { ...ref, action: 'fill', code: 'failed', cause: { code: 'unexpected' }, detail: 'zipfile.BadZipFile: File is not a zip file' } }); },
    offline: async (l) => { await S.idle(l); await delay(14500); },
    // A missing requirement with its import error opened: a long traceback makes the page longer, not a box that scrolls.
    reqDetail: async (l) => {
      const trace = Array.from({ length: 40 }, (_, i) => `  File "/example/site-packages/numpy/core/__init__.py", line ${i + 1}, in <module>`).join('\n');
      await deliver({ ...base(l), ctx: ctx(), requirements: [
        { id: 'numpy', name: 'numpy', status: 'missing', version: null, detail: `ModuleNotFoundError: No module named 'numpy'\n${trace}` },
        { id: 'pillow', name: 'Pillow', status: 'ok', version: '12.0.0', detail: null }] });
      await evaluate('document.querySelector(".req details summary").click()');
      await delay(150);
    },
    // Saved copies opened (ORG-014), and the confirmation before removing old ones: long labels in a 280 px dock.
    saved: async (l) => {
      await deliver({ ...base(l), ctx: ctx(), copies: { count: 1234, bytes: 6_543_210_000, old: 987, old_bytes: 4_321_000_000, days: 7, token: 'offer' } });
      await evaluate('document.querySelector("#saved summary").click()');
      await delay(150);
    },
    savedConfirm: async (l) => { await S.saved(l); await evaluate('document.querySelector("#saved-remove").click()'); await delay(300); },
    residual: async (l) => deliver({ ...base(l), ctx: ctx(), job: 'stopped', text: 'c', msg: { ...ref, code: 'cancelled', remaining: longPath + '.tmp' } }),
    recovery: async (l) => deliver({ ...base(l), ctx: ctx(), removed: { count: 2, bytes: 1234567, failed: 0, recovery: '/example/plugins/storage/removed-0123456789abcdef' } }),
    // Copy on a result: the clipboard answer (or its refusal, without a permission) is a toast in the shared host, bottom-left.
    toast: async (l) => { await S.done(l); await evaluate('document.querySelector("[data-test=saved-copy]").click()'); await delay(150); },
  };

  const THEMES = ['light', 'dark'];
  const LANGS = [['en', 'en_US'], ['pt-BR', 'pt_BR'], ['es', 'es'], ['de', 'de'], ['zh-CN', 'zh_CN'], ['pl', 'pl_PL'], ['ru', 'ru_RU']]; // [page language, what Orca's app_info()["language"] says]
  const WIDTHS = [['dock280', { width: 280, scale: 1 }], ['narrow420', { width: 420, height: 800, scale: 1 }], ['tab1280', { width: 1280, height: 720, scale: 1 }], ['tab1900', { width: 1900, height: 1000, scale: 1 }], ['zoom200-dock', { width: 140, height: 360, scale: 2 }], ['zoom200-tab', { width: 640, height: 360, scale: 2 }]];
  const MATRIX_STATES = ['idle', 'running', 'done', 'error'];
  const EXTRA_STATES = ['loading', 'empty', 'unreadable', 'stale', 'validation', 'runningFill', 'errorUnknown', 'offline', 'toast', 'reqDetail', 'saved', 'savedConfirm', 'residual', 'recovery'];
  const results = [];
  const reducedMotionWait = 500;
  const shot = async (name) => {
    const metrics = await evaluate('(() => ({ w: document.documentElement.scrollWidth, h: document.documentElement.scrollHeight, vh: innerHeight }))()');
    const view = await call('Page.captureScreenshot', { format: 'png' });
    await writeFile(join(out, `MOCK-${name}.png`), Buffer.from(view.data, 'base64'));
    if (metrics.h > metrics.vh + 1) {
      // A sticky app bar is painted mid-page in a beyond-viewport capture: unstick it for the full shot only.
      await evaluate('document.querySelectorAll(".oui-appbar").forEach((e) => { e.style.position = "static"; })');
      const full = await call('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true, clip: { x: 0, y: 0, width: Math.max(metrics.w, 1), height: Math.min(metrics.h, 4000), scale: 1 } });
      await writeFile(join(out, `MOCK-${name}-full.png`), Buffer.from(full.data, 'base64'));
      await evaluate('document.querySelectorAll(".oui-appbar").forEach((e) => { e.style.position = ""; })');
    }
  };
  const run = async (state, theme, [langTag, hostLang], [wName, w]) => {
    if (!only.test(`organizer-${state}-${theme}-${langTag}-${wName}`)) return;
    await open({ theme, language: langTag === 'en' ? 'en-US' : langTag, ...w }); // `loading` has no host language yet: the browser's shows
    await S[state](state === 'loading' ? undefined : hostLang);
    await delay(reducedMotionWait); // let enter transitions (Message) settle before measuring
    const expected = { residual: '#retry-cleanup', recovery: '#saved-recovery', offline: '#offline', reqDetail: '.req details[open] .oui-details-text', error: '#status-error', errorUnknown: '#status-error', validation: '#spacing-error', stale: '#stale',
      unreadable: '.context-problem', toast: '.oui-toast .oui-toast-close', saved: '#saved[open] #saved-remove', savedConfirm: '[data-dlg="confirm"]', running: '#cancel', runningFill: '#cancel', done: '#result', loading: '#context .oui-status[data-state=connecting] ~ [role=progressbar]', empty: '#empty' };
    if (expected[state]) assert(await evaluate(`!!document.querySelector(${JSON.stringify(expected[state])})`), `${state}: ${expected[state]} is not on screen`);
    const m = await evaluate(MEASURE);
    assert.equal(m.lang, langTag, `${state}: the page is in ${m.lang}, not ${langTag}`);
    const name = `organizer-${state}-${theme}-${langTag}-${wName}`;
    if (state === 'running' || state === 'runningFill' || state === 'stale') {
      assert.equal(await evaluate('document.querySelectorAll("#status.oui-sr :is(button, a, input, [tabindex])").length'), 0);
    }
    await shot(name);
    results.push({ name, state, theme, lang: langTag, width: wName, ...m });
    // The declared dock is 280 x 360: both actions, and a running job with its Cancel, are on screen without scrolling.
    if (wName === 'dock280' && state === 'idle') assert(m.fold['#go'] <= 360 && m.fold['#fill'] <= 360, `${name}: Arrange/Fill below the fold ${JSON.stringify(m.fold)}`);
    if (wName === 'dock280' && (state === 'running' || state === 'runningFill')) assert(m.fold['#cancel'] <= 360 && m.fold['[role=progressbar]'] <= 360, `${name}: Cancel or the progress bar below the fold ${JSON.stringify(m.fold)}`);
    if (wName === 'dock280' && state === 'done') assert(m.fold['[data-test="saved-open"]'] <= 360 && m.fold['#again'] != null && m.fold['#again'] <= 360, `${name}: Open or New arrangement below the fold ${JSON.stringify(m.fold)}`);
    // One scroll owner per view: the page. Nothing scrolls inside it.
    assert.deepEqual(m.nestedScroll, [], `${name}: a second scroll owner`);
    // The safety note (brims, supports, check the plate) is rendered wherever the form is, never folded away.
    if (state === 'idle') assert(m.fold['#foot'] != null, `${name}: the safety note is not rendered`);
    process.stdout.write(`${name} overflow=${m.horizontalOverflow} lowContrast=${m.lowContrast.length} violations=${m.violations.length}\n`);
  };

  if (!process.env.ONLY_INTERACTION) {
    for (const theme of THEMES) for (const lang of LANGS) for (const w of WIDTHS) for (const state of MATRIX_STATES) await run(state, theme, lang, w);
    for (const theme of THEMES) for (const lang of LANGS) for (const state of EXTRA_STATES) await run(state, theme, lang, WIDTHS[0]);
    // the widest stress: dock at zoom 200% with the long states
    for (const theme of THEMES) for (const lang of LANGS.slice(1)) for (const state of ['errorUnknown', 'done', 'offline']) await run(state, theme, lang, WIDTHS[3]);
  }

  // ---- interaction (real browser focus semantics)
  const interaction = {};
  // Exercise actual bootstrap with no host bridge, then a late injection and a manual retry.
  await call('Page.navigate', { url: url + '?startup#late' });
  for (let i = 0; i < 200; i++) {
    if (await evaluate('location.hash === "#late" && !!document.querySelector("#retry")').catch(() => false)) break;
    await delay(25);
  }
  assert(await evaluate('!!document.querySelector("#offline") && document.querySelector("#go").disabled && !window.__deliver'));
  await evaluate('window.__bind(); document.querySelector("#retry").click()');
  assert.deepEqual(await posts(), [{ action: 'hello' }]);
  await S.idle('en_US');
  assert.equal(await evaluate('document.querySelector("#go").disabled'), false);
  assert.equal(await evaluate('window.__bindings'), 1);
  interaction.lateBridge = true;
  await open({ theme: 'light', width: 280, language: 'en-US' });
  await S.idle('en_US');
  const stops = []; const rings = [];
  await evaluate('document.body.focus()');
  for (let i = 0; i < 6; i++) {
    await call('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 });
    await call('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9 });
    stops.push(await active());
    await delay(350); // outline-color is transitioned by the foundation: measure when settled
    rings.push(await evaluate('(() => { const e = document.activeElement; const cs = getComputedStyle(e); const t = e.id === "spacing" ? e : e; return { id: e.id, outline: cs.outlineStyle + " " + cs.outlineWidth + " " + cs.outlineColor, outlineOffset: cs.outlineOffset, border: cs.borderTopColor, boxShadow: cs.boxShadow }; })()'));
  }
  interaction.tabOrder = stops; interaction.focusRings = rings;
  assert.deepEqual(stops.slice(0, 4), ['spacing', 'go', 'fill', 'adv'], 'tab order: spacing, Arrange, Fill, Advanced');
  const focusRing = await evaluate('(() => { const e = document.activeElement; const cs = getComputedStyle(e); return { id: e.id, outline: cs.outlineStyle + " " + cs.outlineWidth + " " + cs.outlineColor, boxShadow: cs.boxShadow }; })()');
  interaction.focusRingOnLastStop = focusRing;
  for (const r of rings.filter((x) => x.id)) {
    const m = /rgba?\((\d+), (\d+), (\d+)/.exec(r.outline);
    assert(m && !(+m[1] === 245 && +m[2] === 246 && +m[3] === 248) && !r.outline.includes(', 0)'), `focus ring of #${r.id} is invisible: ${r.outline}`);
  }

  // focus survives refreshes
  await evaluate('document.querySelector("#spacing").focus()');
  for (let i = 0; i < 5; i++) await deliver({ ...base('en_US'), ctx: ctx({ objects: 7 + i }) });
  interaction.focusAfterPolls = await active();
  assert.equal(interaction.focusAfterPolls, 'spacing');

  // real click on Arrange: focus moves to Cancel; when the job ends, to Open
  await evaluate('window.__posts.length = 0');
  const center = async (sel) => evaluate(`(() => { const el = document.querySelector(${JSON.stringify(sel)}); el.scrollIntoView({ block: 'center' }); const r = el.getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
  const click = async (sel) => { const { x, y } = await center(sel); for (const type of ['mouseMoved', 'mousePressed', 'mouseReleased']) await call('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 }); await delay(80); };
  await click('#go');
  interaction.postsAfterClick = await posts();
  const launched = interaction.postsAfterClick.find((m) => m.action === 'arrange');
  assert.equal(launched.action, 'arrange');
  assert.equal(launched.plate, 2);
  assert.equal(launched.selection, 'mock');
  assert(launched.request);
  await deliver({ job: 'j9', request: launched.request, start: true, busy: true, text: 'r', msg: { ...ref, action: 'arrange', code: 'reading' } });
  await delay(120);
  interaction.focusWhileRunning = await active();
  assert.equal(interaction.focusWhileRunning, 'cancel', 'focus moves to Cancel when the run starts');
  await deliver({ job: 'j9', busy: false, done: true, path: longPath, text: 'd', msg: { ...done, action: 'arrange' } });
  await delay(120);
  interaction.focusAfterDone = await active();
  assert.equal(interaction.focusAfterDone, 'open', 'focus moves to Open when the result appears');
  // Enter on Open posts open with the job id
  await evaluate('window.__posts.length = 0');
  await call('Input.dispatchKeyEvent', { type: 'keyDown', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r' });
  await call('Input.dispatchKeyEvent', { type: 'keyUp', key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13 });
  interaction.openByKeyboard = (await posts()).filter((p) => p.action !== 'poll');
  assert.deepEqual(interaction.openByKeyboard, [{ action: 'open', job: 'j9' }]);
  // the copy fallback in a real page: clipboard permission is not granted here, so the honest note must show
  interaction.copyButtonShown = await evaluate('!!document.querySelector("[data-test=saved-copy]")');
  if (interaction.copyButtonShown) { await click('[data-test=saved-copy]'); await delay(300); interaction.copyNote = await evaluate('document.querySelector(".oui-toast strong")?.textContent ?? null'); }

  // notices: a toast sits bottom-left inside the dock and goes when closed; a banner closed stays closed while its
  // condition lasts (polls, a reload) and comes back when the condition changes
  for (const [theme, width] of [['light', 280], ['dark', 280], ['light', 380], ['dark', 380]]) {
    await open({ theme, width, height: 360, language: 'en-US' });
    await S.toast('en_US');
    await delay(400);
    const box = await evaluate('(() => { const r = document.querySelector(".oui-toast").getBoundingClientRect(); return { left: r.left, right: r.right, bottom: r.bottom, vw: innerWidth, vh: innerHeight }; })()');
    assert(box.left === 16 && Math.abs(box.vh - 16 - box.bottom) < 1 && box.right <= box.vw - 16 + 0.5, `toast not bottom-left inside ${width} px: ${JSON.stringify(box)}`);
    if (only.test(`organizer-notices-toast-${theme}-${width}`)) await shot(`organizer-notices-toast-${theme}-${width}`);
    if (width === 280) {
      await click('.oui-toast .oui-toast-close'); await delay(400);
      assert.equal(await evaluate('document.querySelectorAll(".oui-toast").length'), 0, 'a closed toast leaves');
    }
  }
  interaction.toastBottomLeft = true;
  await open({ theme: 'light', width: 280, language: 'en-US' });
  await S.stale('en_US');
  await click('#stale .oui-banner-close');
  const staleAgain = (plate) => deliver({ ...base('en_US'), ctx: ctx({ plate: 1, name: 'Other' }), stale: 'x', stale_ref: { ...ref, plate, action: 'arrange' }, job: 'j', text: 't', msg: done, path: longPath });
  await staleAgain(2);
  assert.equal(await evaluate('!!document.querySelector("#stale")'), false, 'a dismissed banner stays closed while the condition lasts');
  await open({ theme: 'light', width: 280, language: 'en-US' });
  await S.stale('en_US');
  assert.equal(await evaluate('!!document.querySelector("#stale")'), false, 'and after a reload in the same session');
  await staleAgain(3);
  assert.equal(await evaluate('!!document.querySelector("#stale")'), true, 'a banner comes back when its condition changes');
  interaction.bannerDismissal = true;

  await open({ theme: 'light', width: 280, language: 'en-US' });
  await S.idle('en_US');
  const paste = async (value) => evaluate(`(() => {
    const field = document.querySelector('#spacing'), data = new DataTransfer();
    data.setData('text/plain', ${JSON.stringify(value)});
    field.focus(); field.select();
    field.dispatchEvent(new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: data }));
    field.blur();
  })()`);
  await posts();
  await paste('1.5 x 3');
  await click('#fill');
  assert(await evaluate('!!document.querySelector("#spacing-error")'));
  assert(!(await posts()).some((m) => m.action === 'fill'));
  await paste('2.50 mm');
  await click('#fill');
  const fill = (await posts()).find((m) => m.action === 'fill');
  assert.equal(fill.spacing, 2.5);
  assert.equal(fill.plate, 2);
  await click('#cancel');
  await deliver({ ...base('en_US'), job: 'mine', busy: true, text: 'r', request: fill.request });
  assert.deepEqual((await posts()).filter((m) => m.action !== 'poll'), [{ action: 'cancel', job: 'mine' }]);
  await deliver({ start: true, job: 'mine', busy: true, text: 'r', request: fill.request });
  assert(!(await posts()).some((m) => m.action === 'cancel'));
  interaction.pasteAndCancel = true;
  // keyboard: Advanced, the rotation radio group
  await open({ theme: 'light', width: 280, language: 'en-US' });
  await S.idle('en_US');
  await click('#adv > summary'); await delay(300);
  interaction.advancedExpanded = await evaluate('document.querySelector("#adv").open');
  assert.equal(interaction.advancedExpanded, true, 'Advanced opens');
  // What Rotation does is behind its (i): it opens on keyboard focus and is the group's description.
  await evaluate('document.querySelector(".rotation .oui-hint-btn").focus()'); await delay(200);
  interaction.rotationHint = await evaluate('getComputedStyle(document.querySelector("#rotation-help").parentElement).display');
  assert.notEqual(interaction.rotationHint, 'none', 'the rotation (i) opens on focus');
  await evaluate('document.querySelector(".labelled .oui-hint-btn").focus()'); await delay(200);
  const bubble = await evaluate('(() => { const r = document.querySelector("#copies-help").parentElement.getBoundingClientRect(); return { left: r.left, right: r.right, vw: innerWidth }; })()');
  assert(bubble.right > bubble.left && bubble.left >= 0 && bubble.right <= bubble.vw, `the copies (i) is cut by the dock: ${JSON.stringify(bubble)}`);
  if (only.test('organizer-advanced-light-en-dock280')) await shot('organizer-advanced-light-en-dock280');
  await evaluate('document.activeElement.blur()');
  await click('#help > summary'); await delay(200);
  interaction.helpExpanded = await evaluate('document.querySelector("#help").open');
  assert.equal(interaction.helpExpanded, true, 'How it works opens');
  await click('#help > summary'); await delay(200);
  assert.equal(await evaluate('document.querySelector("#help").open'), false, 'How it works closes again');
  await evaluate('document.querySelector("#rotation-auto").focus()');
  for (let i = 0; i < 2; i++) { // Any angle, align to axes, Do not rotate
    for (const type of ['keyDown', 'keyUp']) await call('Input.dispatchKeyEvent', { type, key: 'ArrowDown', code: 'ArrowDown', windowsVirtualKeyCode: 40 });
    await delay(250);
  }
  interaction.focusAfterSelect = await active();
  interaction.rotationLabel = await evaluate('document.querySelector("#rotation-keep").checked ? "keep" : "auto"');
  await evaluate('window.__posts.length = 0');
  await click('#go');
  interaction.rotationSent = (await posts()).filter((p) => p.action !== 'poll');
  assert.equal(interaction.rotationSent[0].rotation, 'keep', 'the chosen rotation is sent');
  assert.equal(interaction.focusAfterSelect, 'rotation-keep', 'arrow keys move between the radio buttons');

  // browser language fallback (no host lang): the page speaks the browser's language, by its primary part
  interaction.browserLanguage = {};
  for (const [browser, want] of [['pt-BR', 'pt-BR|Lendo…'], ['es-MX', 'es|Leyendo…'], ['de-AT', 'de|Wird gelesen…'], ['zh-TW', 'zh-CN|读取中…'], ['fr-FR', 'en|Reading…']]) {
    await open({ theme: 'light', width: 280, language: browser });
    interaction.browserLanguage[browser] = await evaluate('document.documentElement.lang + "|" + document.querySelector("#context").textContent.trim()');
    assert.equal(interaction.browserLanguage[browser], want);
  }
  // Chinese is drawn by a system font that has the glyphs (the embedded Manrope is Latin only): no missing-glyph boxes
  await open({ theme: 'light', width: 280, language: 'zh-CN' });
  await S.done('zh_CN');
  await call('DOM.enable'); await call('CSS.enable');
  const { root: domRoot } = await call('DOM.getDocument');
  interaction.chineseFonts = {};
  for (const sel of ['#context', '.oui-saved-meta', '[data-test="saved-open"] .oui-btn-label', '#status .oui-banner-text strong', '#result .checks li']) {
    const { nodeId } = await call('DOM.querySelector', { nodeId: domRoot.nodeId, selector: sel });
    const { fonts } = await call('CSS.getPlatformFontsForNode', { nodeId });
    interaction.chineseFonts[sel] = fonts.map((f) => `${f.familyName} (${f.glyphCount})`);
    assert(fonts.length && !fonts.some((f) => /last ?resort/i.test(f.familyName)), `${sel}: a glyph has no font: ${JSON.stringify(fonts)}`);
    assert(fonts.some((f) => f.familyName !== 'Manrope'), `${sel}: no system font was used for Chinese: ${JSON.stringify(fonts)}`);
  }
  // Chinese quotes and ellipsis are drawn full width by the Chinese font, not as Manrope's narrow Latin marks
  await evaluate('(() => { const s = document.createElement("span"); s.id = "cjk-punct"; s.textContent = "“”‘’…"; document.querySelector("#result .checks li").append(s); return s.offsetWidth; })()'); // laid out before its fonts are asked for
  const { nodeId: punctNode } = await call('DOM.querySelector', { nodeId: (await call('DOM.getDocument')).root.nodeId, selector: '#cjk-punct' });
  const punctFonts = (await call('CSS.getPlatformFontsForNode', { nodeId: punctNode })).fonts;
  interaction.chineseFonts['#cjk-punct'] = punctFonts.map((f) => `${f.familyName} (${f.glyphCount})`);
  assert(punctFonts.length && !punctFonts.some((f) => /manrope/i.test(f.familyName)), `Chinese punctuation drawn by Manrope: ${JSON.stringify(punctFonts)}`);
  await evaluate('document.querySelector("#cjk-punct").remove()');
  await call('CSS.disable'); await call('DOM.disable');
  // the embedded face is the one that renders (under a policy without font-src data: the page falls back to the system font)
  interaction.manropeLoaded = await evaluate('document.fonts.ready.then(() => document.fonts.check("13px Manrope"))');
  assert.equal(interaction.manropeLoaded, true, 'Manrope is embedded and loaded');
  // reduced motion
  await open({ theme: 'light', width: 280, language: 'en-US', reducedMotion: true });
  await S.idle('en_US');
  interaction.reducedMotion = await evaluate('(() => { const cs = (s) => getComputedStyle(document.querySelector(s)).transitionDuration; return { go: cs("#go"), spacing: cs("#spacing") }; })()');

  const allViolations = results.flatMap((r) => r.violations);
  const consoleProblems = events.filter((e) => (e.method === 'Runtime.exceptionThrown') || (e.method === 'Log.entryAdded' && ['error', 'warning'].includes(e.params.entry.level)) || (e.method === 'Runtime.consoleAPICalled' && ['error', 'warning'].includes(e.params.type)))
    .map((e) => JSON.stringify(e.params).slice(0, 300));
  const summary = {
    artifactSha256: sha, artifactBytes: html.length, csp: CSP, screenshots: results.length,
    overflowCases: results.filter((r) => r.horizontalOverflow).map((r) => r.name),
    lowContrastCases: results.filter((r) => r.lowContrast.length).map((r) => ({ name: r.name, low: r.lowContrast })),
    cspViolations: allViolations, consoleProblems, networkRequestsToServer: [...new Set(requests.map((r) => r.split('?')[0]))],
    interaction,
  };
  summary.nestedScroll = results.filter((r) => r.nestedScroll.length).map((r) => ({ name: r.name, nested: r.nestedScroll }));
  summary.clippedButtons = results.filter((r) => r.clipped.length).map((r) => ({ name: r.name, clipped: r.clipped }));
  // A translation may not cut text that English shows whole. What English cuts too is a long name or path, cut on purpose.
  const english = new Map(results.filter((r) => r.lang === 'en').map((r) => [r.name.replace('-en-', '-*-'), r.cut]));
  const cutInEnglish = (r, c) => { const en = english.get(r.name.replace(`-${r.lang}-`, '-*-')); return en.includes(c) || (r.cutTitled[c] ?? []).some((a) => en.includes(a)); };
  summary.cutByTranslation = results.filter((r) => r.lang !== 'en' && english.has(r.name.replace(`-${r.lang}-`, '-*-')))
    .map((r) => ({ name: r.name, cut: r.cut.filter((c) => !cutInEnglish(r, c)) })).filter((r) => r.cut.length);
  summary.languages = Object.fromEntries(LANGS.map(([tag]) => [tag, results.filter((r) => r.lang === tag).length]));
  await writeFile(join(out, 'results.json'), JSON.stringify({ summary, results }, null, 1));
  await writeFile(join(out, 'summary.json'), JSON.stringify(summary, null, 1));
  console.log(JSON.stringify(summary, null, 1));
  assert.deepEqual(summary.overflowCases, [], 'no page scrolls sideways');
  assert.deepEqual(summary.cspViolations, [], 'no CSP violation');
  assert.deepEqual(summary.consoleProblems, [], 'no console error or warning');
  assert.deepEqual(summary.networkRequestsToServer, ['/panel.html'], 'the page requests nothing but itself');
  assert.deepEqual(summary.clippedButtons, [], 'no button label is cut');
  assert.deepEqual(summary.nestedScroll, [], 'one scroll owner per view: no scroller inside a scrolling ancestor or page');
  assert.deepEqual(summary.cutByTranslation, [], 'no translation is cut where English is shown whole');
} finally {
  await chrome.close();
  server.close();
}
