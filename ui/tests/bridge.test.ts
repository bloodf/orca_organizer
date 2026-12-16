import { afterEach, describe, expect, it, vi } from 'vitest';
import { createOrganizer } from '../src/store';
import { hostBridge } from '../src/protocol';

afterEach(() => {
  vi.useRealTimers();
  delete (globalThis as { orca?: unknown }).orca;
});

describe('host bridge', () => {
  it('mounts offline and binds once when an incomplete bridge is injected late', async () => {
    vi.useFakeTimers();
    expect(hostBridge()).toBeNull();
    (globalThis as { orca?: unknown }).orca = { postMessage() {} }; // half a bridge is not a bridge
    const store = createOrganizer(hostBridge(), { navigatorLanguage: 'es' });
    store.start();
    try {
      expect(store.state.offline).toBe(true);
      expect(store.lang.value).toBe('es');
      store.retry();
      expect(store.state.retrying).toBe(false);
      const postMessage = vi.fn(), onMessage = vi.fn();
      globalThis.orca = { postMessage, onMessage };
      await vi.advanceTimersByTimeAsync(1000);
      expect(onMessage).toHaveBeenCalledExactlyOnceWith(expect.any(Function));
      expect(postMessage.mock.calls).toEqual([[{ action: 'hello' }]]);
      onMessage.mock.calls[0][0]({ sync: true, busy: false, lang: 'de', selection: 'k', ctx: { plate: 2, objects: 1 } });
      expect(store.state.offline).toBe(false);
      expect(store.lang.value).toBe('de');
      await vi.advanceTimersByTimeAsync(6000);
      expect(postMessage.mock.calls.slice(1)).toEqual([[{ action: 'poll' }], [{ action: 'poll' }]]);
      expect(onMessage).toHaveBeenCalledTimes(1);
    } finally {
      store.stop();
    }
  });

  it('returns the bridge the host injected', () => {
    const bridge = { postMessage() {}, onMessage() {} };
    (globalThis as { orca?: unknown }).orca = bridge;
    expect(hostBridge()).toBe(bridge);
  });
});
