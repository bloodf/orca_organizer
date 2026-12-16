// Run after npm run build: node tests/compact-feedback.mjs
// A dock at 200% zoom. Test the built panel with a local bridge and both clipboard APIs denied.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { launch } from '@orca-plugins/ui-foundation/testing/chrome.mjs';

const languages = { en: 'en_US', 'pt-BR': 'pt_BR', es: 'es', de: 'de', 'zh-CN': 'zh_CN', pl: 'pl_PL', ru: 'ru_RU' };
const panel = new URL('../dist/index.html', import.meta.url).href;
const path = '/example/storage/long-project-name-arranged-20261111-195500-1f3ffe.3mf';
const chrome = await launch();

function mockHost() {
  window.posts = [];
  window.orca = { onMessage: fn => { window.deliver = fn; }, postMessage: m => window.posts.push(m) };
  Object.defineProperty(navigator, 'clipboard', { value: { async writeText() { throw new DOMException('Denied', 'NotAllowedError'); } } });
  document.execCommand = () => false;
}

async function settle() {
  const frame = () => new Promise(resolve => requestAnimationFrame(resolve));
  await frame();
  await document.fonts.ready;
  await Promise.allSettled(document.getAnimations().filter(a => a.effect.getTiming().iterations !== Infinity).map(a => a.finished));
  await frame();
}

function copyState() {
  const toast = document.querySelector('.oui-toast[data-toast-tone=warn]');
  const text = toast.querySelector('.oui-toast-text');
  const box = toast.getBoundingClientRect();
  return {
    lang: document.documentElement.lang, selection: getSelection().toString(), message: text.innerText,
    live: toast.getAttribute('aria-live'), role: toast.getAttribute('role'),
    fits: box.top >= 0 && box.bottom <= innerHeight && [toast, text].every(el =>
      el.scrollHeight <= el.clientHeight && el.scrollWidth <= el.clientWidth),
  };
}

function dialogState() {
  const dialog = document.querySelector('[role=dialog][data-dlg]');
  const content = dialog.querySelector('.oui-dialog-content');
  const visible = selector => {
    const el = dialog.querySelector(selector);
    const r = el.getBoundingClientRect();
    const d = dialog.getBoundingClientRect();
    return r.top >= Math.max(0, d.top) && r.bottom <= Math.min(innerHeight, d.bottom) &&
      el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
  };
  return {
    safeFocus: document.activeElement.matches('[data-dlg=cancel]'),
    title: visible('.oui-dialog-title'), keep: visible('[data-dlg=cancel]'), move: visible('[data-dlg=confirm]'),
    warning: content.scrollTop === 0 && content.clientHeight >= parseFloat(getComputedStyle(content).lineHeight) &&
      (content.scrollHeight <= content.clientHeight || getComputedStyle(content).overflowY === 'auto'),
    requested: window.posts.some(m => m.action === 'remove_copies'),
  };
}

try {
  const page = await chrome.newPage();
  await page.size(140, 210, 2);
  await page.init(`(${mockHost})()`);
  const deliver = async message => {
    await page.evaluate(`window.deliver(${JSON.stringify({ sync: true, busy: false, selection: 'fixture', ctx: { plate: 2, objects: 1 }, ...message })})`);
    await page.evaluate(`(${settle})()`);
  };
  const click = async selector => {
    await page.evaluate(`document.querySelector('${selector}').click()`);
    await page.evaluate(`(${settle})()`);
  };

  for (const [lang, code] of Object.entries(languages)) {
    await test(`${lang} copy fallback fits without scrolling`, async () => {
      await page.goto(panel);
      await deliver({ lang: code, job: 'example', path, text: 'Done', msg: { code: 'done', plate: 2, placed: 1, open: 'asked' } });
      await click('[data-test=saved-copy]');
      const result = await page.evaluate(`(${copyState})()`);
      assert.equal(result.lang, lang);
      assert.equal(result.selection, path);
      assert.equal(result.live, 'polite');
      assert.equal(result.role, 'status');
      for (const key of [lang === 'de' ? 'Strg+C' : 'Ctrl+C', 'Mac', '⌘C']) assert.ok(result.message.includes(key), key);
      assert.ok(result.fits, result.message);
    });
    await test(`${lang} recovery starts on Keep with the question and actions visible`, async () => {
      await page.goto(panel);
      await deliver({ lang: code, copies: { count: 1234, old: 987, days: 7, bytes: 6543210000, old_bytes: 4321000000, token: 'example' } });
      await click('#saved summary');
      await click('#saved-remove');
      assert.deepEqual(await page.evaluate(`(${dialogState})()`),
        { safeFocus: true, title: true, keep: true, move: true, warning: true, requested: false });
    });
  }
  await page.close();
} finally {
  await chrome.close();
}
