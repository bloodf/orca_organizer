// Edge cases of the page's logic that the panel walk does not reach: missing keys, unknown codes, hosts without a
// canvas, and calls made outside the app.
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createApp, defineComponent, h } from 'vue';
import { detectHostTheme } from '../src/hostTheme';
import { LANGS, localeOf, strings } from '../src/messages';
import { describe as describeMsg, jobRef, translate } from '../src/status';
import { useOrganizer } from '../src/useOrganizer';
import type { JobMsg } from '../src/protocol';

afterEach(() => {
  document.documentElement.removeAttribute('style');
  vi.restoreAllMocks();
});

describe('translations at their edges', () => {
  it('counts copies with no count as none, in every language', () => {
    for (const lang of LANGS) {
      const none = strings(lang).count({ i: 0, n: null, count: null, subject: '' });
      expect(none, lang).toBe(strings(lang).count({ i: 0, n: null, count: 0, subject: '' }));
      expect(strings(lang).count({ i: 0, n: 3, count: null, subject: '' }), lang).not.toContain('·'); // no subject, no separator
    }
  });

  it('falls back to English for a missing key and calls a function entry with its arguments', () => {
    expect(translate('de', 'nope.missing')).toBe('undefined');
    expect(translate('pt-BR', 'plateLabel', { plate: 3 })).toBe('Placa 3');
    expect(translate('en', 'title')).toBe('Organizer');
  });

  it('has no text for an unknown message code or progress phase, so the plugin English is shown instead', () => {
    const ref = (m: JobMsg) => jobRef('en', m);
    expect(describeMsg('en', ref, { code: 'mystery' } as unknown as JobMsg)).toBeNull();
    expect(describeMsg('en', ref, { code: 'progress', phase: 'warp' })).toBeNull();
    expect(describeMsg('en', ref, { code: 'progress' })).toBeNull();
    // a progress message without numbers still draws, from zero
    expect(describeMsg('en', ref, { code: 'progress', phase: 'place', plate: 1, stem: 'P' })!.progress).toEqual({ i: 0, n: null, count: null, subject: '' });
    // a done message without counts or extras
    expect(describeMsg('en', ref, { code: 'done', added: 2 })!.lines.map((l) => l.text)).toEqual(['Placed 0 objects.', 'Filled the plate with 2 extra copies.']);
  });

  it('explains a failure with no cause as unexpected, with its detail', () => {
    const lines = describeMsg('en', (m) => jobRef('en', m), { code: 'failed', detail: 'boom' })!.lines;
    expect(lines.map((l) => l.kind)).toEqual(['main', 'cause', 'next', 'detail']);
    const startNoDetail = describeMsg('en', (m) => jobRef('en', m), { code: 'start_failed', cause: { code: 'something_new' } })!.lines;
    expect(startNoDetail.map((l) => l.kind)).toEqual(['main', 'next']); // unknown cause, nothing to show behind it
    const saveNoDetail = describeMsg('en', (m) => jobRef('en', m), { code: 'save_failed', plate: 1 })!.lines;
    expect(saveNoDetail.some((l) => l.kind === 'detail')).toBe(false);
  });

  it.each(LANGS)('shows retry instructions outside the technical details on a busy save in %s', (lang) => {
    const failure: JobMsg = { code: 'save_failed', plate: 1, action: 'fill', detail: 'copies.lock' };
    const view = (msg: JobMsg) => describeMsg(lang, (m) => jobRef(lang, m), msg)!.lines;
    expect(view(failure).some(l => l.kind === 'next')).toBe(false);
    const busy = view({ ...failure, saveBusy: true });
    const next = busy.find(l => l.kind === 'next');
    expect(next?.text).toBeTruthy();
    expect(busy[busy.length - 1]).toMatchObject({ kind: 'detail', text: 'copies.lock' });
    if (lang !== 'en') expect(next!.text).not.toContain('Another window');
  });
  it('writes Spanish and German numbers the way the system region does', () => {
    const languages = vi.spyOn(navigator, 'languages', 'get');
    languages.mockReturnValue(['de-CH', 'en-US']);
    expect(localeOf('de')).toBe('de-CH');
    languages.mockReturnValue(['es-MX']);
    expect(localeOf('es')).toBe('es-MX');
    languages.mockReturnValue(['fr-FR']);
    expect(localeOf('es')).toBe('es');
    expect(localeOf('pl')).toBe('pl-PL');
    expect(localeOf('ru')).toBe('ru-RU');
  });
});

describe('host theme without a usable canvas', () => {
  const colour = (value: string) => document.documentElement.style.setProperty('--orca-bg', value);

  it('reads a named colour through a canvas', () => {
    const fake = { fillStyle: '' };
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(
      new Proxy(fake, { set: (t, k, v) => ((t as Record<string, unknown>)[k as string] = v === 'black' ? '#000000' : v, true) }) as never,
    );
    colour('black');
    expect(detectHostTheme()).toBe('dark');
  });

  it('falls back to the system preference when no canvas or the canvas throws', () => {
    colour('hsl(0 0% 10%)');
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    expect(detectHostTheme()).toBe('light');
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(() => {
      throw new Error('no canvas');
    });
    expect(detectHostTheme()).toBe('light');
  });

  it('says light when reading the styles fails', () => {
    vi.spyOn(window, 'getComputedStyle').mockImplementation(() => {
      throw new Error('detached');
    });
    expect(detectHostTheme()).toBe('light');
  });
});

describe('the store outside the app', () => {
  it('fails loudly when a component is used without the organizer', () => {
    const errors: unknown[] = [];
    const app = createApp(defineComponent({ setup: () => (useOrganizer(), () => h('div')) }));
    app.config.errorHandler = (e) => void errors.push(e);
    app.config.warnHandler = () => {};
    app.mount(document.createElement('div'));
    expect(String(errors[0])).toContain('Organizer store is not provided');
  });
});
