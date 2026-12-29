import { computed, reactive } from 'vue';
import { showToast } from '@orca-plugins/ui-foundation/src/components/toast';
import { localeOf, numberFormat, pickLang, strings, type Lang } from './messages';
import { hostBridge, MAX_COPIES, MAX_MARGIN, type Bridge, type Copies, type Ctx, type HostMessage, type Prefs, type Removed, type Requirement, type Rotation, type StaleRef } from './protocol';
import { describe, jobRef, splitLines, translate, type StatusLine, type StatusSource, type StatusView } from './status';

const BUSY_POLL_MS = 1000;
const IDLE_POLL_MS = 3000;
const SILENCE_MS = 10_000;

/** Element ids the panel moves focus to. Components render these ids. */
export type FocusId = 'margin' | 'spacing' | 'go' | 'fill' | 'cancel' | 'open';

const capital = (text: string) => text.charAt(0).toLocaleUpperCase() + text.slice(1);

export interface OrganizerOptions {
  /** The browser's language; the host's language (from the plugin) wins once it is known. */
  navigatorLanguage?: string | null;
  now?: () => number;
  /** Called with the new theme-probing request on every tick (see hostTheme.ts). */
  onTick?: () => void;
}

/**
 * All state of the panel. The plugin (Python) owns the job; the page only shows its state and sends requests,
 * so a closed, reloaded or second page (Organizer tab and dock) always agrees with it.
 */
export function createOrganizer(bridge: Bridge | null, options: OrganizerOptions = {}) {
  const now = options.now ?? Date.now;
  const navLang = options.navigatorLanguage ?? (typeof navigator !== 'undefined' ? navigator.language : null);

  const state = reactive({
    hostLang: null as string | null,
    ctx: null as Ctx | null,
    context: '',
    stale: '',
    staleRef: null as StaleRef | null,
    status: null as StatusSource | null,
    offline: !bridge,
    bridgeMissing: !bridge,
    launchMissing: false,
    selection: '',
    offlineAt: 0, // when the plugin went silent: the offline banner's identity, so a new silence shows it again
    retrying: false,
    busy: false,
    cancelling: false,
    path: null as string | null,
    resultVisible: false,
    formOpen: false, // the dock shows one thing at a time: true once the user went from a result back to the form
    job: null as string | null, // the job the status is about: the identity of its banners (dismissed per run)
    errorSeq: 0, // errors the plugin sent outside a job (start_failed): each one is news, even the same sentence again
    spacing: 2 as number | null,
    rotation: 'auto' as Rotation,
    copies: null as number | null, // Fill's copy limit; empty: as many as fit
    margin: 0 as number | null, // mm kept free along the bed edge, on top of the spacing; empty: none
    marginInvalid: false,
    spacingInvalid: false,
    pasteError: false,
    validation: false, // a local input error: shown over whatever the plugin says, until the input changes
    focus: null as { id: FocusId; seq: number } | null,
    requirements: [] as Requirement[], // from the plugin; empty until the first sync
    saved: null as Copies | null, // the arranged copies in the plugin's folder; null until the plugin knows
    savedUnavailable: false,
    recovery: '',
    rechecking: false,
  });

  // Plain bookkeeping that never needs to redraw anything.
  let job: string | null = null;
  let done: string | null = null;
  let pending: { request: string; at: number } | null = null;
  const cancelOnStart = new Set<string>();
  let lastSeq = -1;
  /** Arrange or Fill failed to start: Python still holds the previous job, so its polls must not replace the failure. */
  let startFailed = false;
  let last = now();
  let retryAt = 0;
  let focusSeq = 0;
  let prefsApplied = false;
  let alive = true;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const lang = computed<Lang>(() => pickLang(state.hostLang || navLang));
  const s = computed(() => strings(lang.value));
  const t = (key: string, args?: Record<string, unknown>) => translate(lang.value, key, args);
  const ref = (m: { stem?: string | null; plate?: number }) => jobRef(lang.value, m);

  const loading = computed(() => (!state.ctx && !state.context) || (!!state.ctx?.plate && !state.selection));
  /** The project could not be read: one sentence in the page language. What the host said is `ctxDetail`, shown on request. */
  const ctxProblem = computed(() => (state.ctx && state.ctx.problem ? s.value.ctxProblem : ''));
  const ctxDetail = computed(() => state.ctx?.problem ?? '');
  const ctxText = computed(() => {
    const c = state.ctx;
    if (c && c.plate) return s.value.ctx({ name: c.name || s.value.untitledProject, plate: c.plate, objects: c.objects });
    if (ctxProblem.value) return ctxProblem.value;
    return state.context || s.value.reading;
  });
  const goLabel = computed(() => (state.ctx && state.ctx.plate ? s.value.go({ plate: state.ctx.plate }) : s.value.goNone));
  const fillLabel = computed(() => (state.ctx && state.ctx.plate ? s.value.fill({ plate: state.ctx.plate }) : s.value.fillNone));
  const plateText = computed(() => (state.ctx && state.ctx.plate ? s.value.plateLabel({ plate: state.ctx.plate }) : ''));
  const projectName = computed(() => (state.ctx && state.ctx.plate ? state.ctx.name || s.value.untitledProject : ''));
  /** Names of what Arrange and Fill need and could not be loaded: both stay off while any is missing. */
  const missing = computed(() => state.requirements.filter((r) => r.status === 'missing').map((r) => r.name));
  const blockedText = computed(() => (missing.value.length ? s.value.reqBlocked({ names: missing.value.join(s.value.list) }) : ''));
  const staleText = computed(() => (state.staleRef ? s.value.stale({ ref: ref(state.staleRef) }) : state.stale));
  /** The project has nothing to arrange (the count is the whole project's: the host does not say what is on a plate). */
  const empty = computed(() => !!state.ctx && !state.ctx.problem && state.ctx.objects === 0);
  /**
   * Why Arrange and Fill are off: the id of the element that says so (a banner, the bar's state), or '' when they can run.
   * The buttons point at it with aria-describedby and `run` refuses the same cases.
   */
  const blockedBy = computed(() =>
    state.busy ? 'busy-hint'
      : missing.value.length ? 'req-hint'
        : state.offline ? 'offline'
          : loading.value ? 'context'
            : ctxProblem.value ? 'context-problem'
              : empty.value ? 'empty'
                : '');

  const statusView = computed<StatusView>(() => {
    const line = (text: string, kind: StatusLine['kind'] = 'info') => splitLines('info', kind, text);
    const src = state.status;
    if (src?.kind === 'starting') return { lines: line(s.value.starting), error: false, progress: null };
    if (src?.kind === 'job') {
      const described = src.msg ? describe(lang.value, ref, src.msg) : null;
      if (described) return { lines: described.lines, error: src.error, progress: state.busy ? described.progress : null };
      const text = src.hasPath
        ? src.text
            .split('\n')
            .filter((l) => !l.startsWith('Saved as: '))
            .join('\n')
        : src.text;
      return { lines: line(text), error: src.error, progress: null };
    }
    return { lines: [], error: false, progress: null }; // nothing ran yet: the page says nothing
  });

  const progress = computed(() => statusView.value.progress);
  const hasCount = computed(() => !!progress.value && (progress.value.n != null || progress.value.count != null));
  const percent = computed(() => {
    const p = progress.value;
    return p && p.n != null && p.n > 0 ? Math.round((p.i / p.n) * 100) : null;
  });
  const countText = computed(() => (progress.value && hasCount.value ? s.value.count(progress.value) : ''));

  /** The running job as the job card shows it. The full sentence stays in the status region for screen readers. */
  /** The run is for the plate selected now, the one the buttons name. */
  const selectedPlate = (plate: number) => !state.offline && !loading.value && !ctxProblem.value && state.ctx?.plate === plate;
  const jobView = computed(() => {
    const src = state.status;
    const m = src?.kind === 'job' ? src.msg : null;
    const prefix = m && m.plate != null ? ref(m) + s.value.sep : '';
    const first = statusView.value.lines[0]?.text ?? '';
    const plate = m?.plate ?? state.ctx?.plate ?? null;
    const p = progress.value;
    return {
      phase: capital(prefix && first.startsWith(prefix) ? first.slice(prefix.length) : first),
      name: m?.stem || state.ctx?.name || s.value.untitledProject,
      // The button that started it named the selected plate: say the plate only when the run is for another one.
      detail: [plate != null && !selectedPlate(plate) ? s.value.plateLabel({ plate }) : '', p ? (p.n != null ? p.subject : countText.value) : ''].filter(Boolean).join(' · '),
      figure: p && p.n != null ? s.value.countShort({ i: p.i, n: p.n }) : p && p.count != null ? '+' + numberFormat(lang.value)(p.count) : '',
    };
  });

  /** The saved copy as its card shows it: the project (not the generated file name), what was done and when, and how opening it went. */
  const result = computed(() => {
    const src = state.status;
    const m = src?.kind === 'job' && src.msg?.code === 'done' && src.msg.plate != null ? src.msg : null;
    const file = (state.path ?? '').split(/[\\/]/).pop() ?? '';
    // The plugin stamps the copy's name: <project>-arranged-YYYYMMDD-HHMMSS-<id>.3mf. The last stamp is this copy's:
    // a project opened from an earlier copy already carries one in its name.
    const at = /-arranged-(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)\d\d-[^-]*$/.exec(file)?.slice(1).map(Number);
    const time = at ? new Intl.DateTimeFormat(localeOf(lang.value), { hour: 'numeric', minute: '2-digit' }).format(new Date(at[0], at[1] - 1, at[2], at[3], at[4])) : '';
    return {
      file,
      name: m ? m.stem || s.value.untitledProject : file,
      meta: [m ? s.value.resWhat[m.action === 'fill' && m.added ? 'fill' : 'arrange']({ plate: m.plate as number }) : '', time].filter(Boolean).join(' · '),
      open: m?.open ?? null,
    };
  });

  const activeId = (): string => {
    const a = typeof document !== 'undefined' ? document.activeElement : null;
    return !a || a === document.body ? 'body' : a.id;
  };
  const requestFocus = (id: FocusId) => {
    state.focus = { id, seq: ++focusSeq };
  };

  function setBusy(busy: boolean) {
    const was = state.busy;
    const active = activeId(); // read before the controls change state: they may lose focus when disabled
    state.busy = busy;
    if (!busy) state.cancelling = false;
    // Keep focus where the user can still act: Cancel while running, the result (or Arrange) afterwards.
    // The dock hides the form during a run: focus anywhere in it (spacing, Advanced, copies) goes to Cancel, not to the body.
    const inForm = typeof document !== 'undefined' && !!document.activeElement?.closest('.pane-form');
    if (busy && !was && (active === 'go' || active === 'fill' || inForm)) requestFocus('cancel');
    if (!busy && was && (active === 'cancel' || active === 'body')) requestFocus(state.resultVisible ? 'open' : 'go');
  }

  /** The plugin's remembered settings, once per page and only before the user changed anything. */
  function applyPrefs(p: Prefs) {
    prefsApplied = true;
    if (typeof p.spacing === 'number' && Number.isFinite(p.spacing) && p.spacing >= 0) state.spacing = p.spacing;
    if (p.rotation === 'auto' || p.rotation === 'right' || p.rotation === 'keep') state.rotation = p.rotation;
    if (Number.isInteger(p.copies) && p.copies! >= 1 && p.copies! <= MAX_COPIES) state.copies = p.copies!;
    if (typeof p.margin === 'number' && Number.isInteger(p.margin * 10) && p.margin >= 0 && p.margin <= MAX_MARGIN) state.margin = p.margin;
  }

  function onMessage(m: HostMessage) {
    if (!alive || (m.seq != null && m.seq <= lastSeq)) return;
    if (m.seq != null) lastSeq = m.seq;
    last = now();
    state.bridgeMissing = false;
    if (state.offline || state.retrying) {
      state.offline = false;
      state.retrying = false;
    }
    if (m.lang) state.hostLang = m.lang;
    if ('context' in m) state.context = m.context || '';
    if (m.ctx) {
      state.ctx = m.ctx;
      state.selection = m.selection ?? '';
    }
    if (m.requirements) {
      // Check again: the plugin answers "unknown" while it retries. What was missing stays on screen (and Arrange and Fill
      // stay off) until it knows, so the page does not flash "all fine" in between.
      const retrying = missing.value.length > 0 && m.requirements.some((r) => r.status === 'unknown');
      if (!retrying) state.requirements = m.requirements;
      state.rechecking = retrying;
    }
    if (m.prefs && !prefsApplied && !state.busy) applyPrefs(m.prefs);
    if ('copies' in m) {
      state.saved = m.copies ?? null;
      state.savedUnavailable = m.copies === null;
    }
    if (m.removed) copiesRemoved(m.removed);
    // A poll can acknowledge a click whose start message was lost. A delayed reply about the
    // previous idle job cannot acknowledge it or bring back a result hidden by a failed start.
    const wasStarting = state.status?.kind === 'starting';
    const matches = !!m.request && pending?.request === m.request;
    const acknowledged = !!m.job && !!m.request && (matches || cancelOnStart.has(m.request));
    if (m.sync && !m.start && !m.busy && !matches && (m.job ?? null) === job && (pending || startFailed)) return;
    if (m.start_error && m.request) {
      cancelOnStart.delete(m.request);
      if (pending && !matches) return;
    }
    if (matches || m.start || m.busy || m.start_error || m.msg?.code === 'start_failed') {
      pending = null;
      state.launchMissing = false;
    }
    if (m.sync || m.start || acknowledged) {
      startFailed = false;
      if (m.job !== job || wasStarting) state.cancelling = false;
      job = m.job ?? null;
      state.job = job;
      if (m.request && job && cancelOnStart.delete(m.request) && m.busy) {
        state.cancelling = true;
        bridge?.postMessage({ action: 'cancel', job });
      }
      if (!m.path) {
        state.resultVisible = false;
        state.path = null;
      }
    } else if ('job' in m && m.job !== job) {
      return; // a late message of an older job
    }
    if ('stale' in m) {
      // After the early returns: an ignored sync of a hidden job must not bring back that job's stale note.
      state.stale = m.stale || '';
      state.staleRef = m.stale_ref || null;
    }
    if (m.start) {
      state.validation = false;
      state.stale = ''; // a new run (also one started on the other surface) is for the current selection
      state.staleRef = null;
    }
    if ('text' in m) {
      state.status = { kind: 'job', msg: m.msg || null, text: m.text ?? '', error: !!m.error, hasPath: !!m.path };
      if (m.msg?.code === 'start_failed') {
        state.cancelling = false;
        // Also when the start was pressed on the other open surface (tab or dock panel): the failure is the latest
        // word on both, and the previous job's result would sit under it and come back with the next poll.
        // An error of a poll, open or finish is not a start: it leaves the result and later syncs alone.
        startFailed = !m.sync && !m.busy && (wasStarting || !!m.start_error);
        if (startFailed) {
          state.resultVisible = false;
          state.path = null;
          state.stale = ''; // the note was about the hidden run
          state.staleRef = null;
        }
      }
      // A job's error is already its own (the job id is in the banner key); one outside a job is counted.
      if (m.error && !('job' in m)) state.errorSeq++;
    }
    if (m.path) {
      done = m.job ?? null;
      if (state.path !== m.path) {
        state.formOpen = false;
      }
      state.path = m.path;
      state.resultVisible = true;
    }
    if ('busy' in m) setBusy(!!m.busy); // after the result is set: focus may land on Open
    if (m.relay && !state.cancelling) bridge?.postMessage({ action: m.relay as 'finish', job: m.job ?? null });
  }

  function run(action: 'arrange' | 'fill') {
    if (blockedBy.value || !state.ctx?.plate || !state.selection || !bridge) return;
    prefsApplied = true;
    const v = state.spacing;
    if (state.pasteError || v == null || !Number.isFinite(v) || v < 0) {
      state.validation = true;
      state.spacingInvalid = true;
      requestFocus('spacing');
      return;
    }
    if (state.marginInvalid) {
      requestFocus('margin');
      return;
    }
    state.validation = false;
    state.status = { kind: 'starting' };
    state.launchMissing = false;
    const request = crypto.getRandomValues(new Uint32Array(4)).join('-');
    pending = { request, at: now() };
    state.path = null;
    state.stale = '';
    state.staleRef = null;
    state.resultVisible = false;
    state.formOpen = false;
    state.cancelling = false;
    setBusy(true);
    const copies = action === 'fill' && state.copies != null ? { copies: state.copies } : {};
    // Sent only when set: a plugin older than the margin reads the same request as before.
    const margin = state.margin ? { margin: state.margin } : {};
    bridge.postMessage({ action, request, selection: state.selection, plate: state.ctx.plate, spacing: v, rotation: state.rotation, ...copies, ...margin });
  }

  function setSpacing(value: number | null) {
    prefsApplied = true;
    if (state.pasteError && value == null) return;
    state.pasteError = false;
    state.spacing = value;
    state.spacingInvalid = false;
    state.validation = false;
  }

  function rejectPaste() {
    prefsApplied = true;
    state.spacing = null;
    state.pasteError = state.spacingInvalid = state.validation = true;
    requestFocus('spacing');
  }

  function setRotation(value: Rotation) {
    prefsApplied = true;
    state.rotation = value;
  }

  function setCopies(value: number | null) {
    prefsApplied = true;
    state.copies = value;
  }

  function setMargin(value: number | null) {
    prefsApplied = true;
    if (state.marginInvalid && value == null) return; // blur after a rejected paste
    state.marginInvalid = value != null && (!Number.isInteger(value * 10) || value < 0 || value > MAX_MARGIN);
    state.margin = state.marginInvalid ? null : value;
  }

  function cancel() {
    if (!state.busy || state.cancelling) return;
    state.cancelling = true;
    if (pending) {
      cancelOnStart.add(pending.request);
      poll(); // ask for the matching id now, even if the original start reply was dropped
    } else bridge?.postMessage({ action: 'cancel', job });
  }

  function open() {
    bridge?.postMessage({ action: 'open', job: done });
  }

  function retryCleanup() {
    bridge?.postMessage({ action: 'retry_cleanup', job });
  }

  /** After the saved copy's Copy path: a toast says whether the clipboard took it (if not, the card shows the path, selected). */
  function pathCopied(ok: boolean) {
    showToast(ok ? { tone: 'success', title: s.value.copied, key: 'copy' } : { tone: 'warn', title: s.value.copyFail, key: 'copy' });
  }

  /** From a result back to the form (the dock hides the form while a result is shown). */
  function again() {
    state.formOpen = true;
    requestFocus('spacing');
  }

  function offerChanged() {
    showToast({ tone: 'warn', title: s.value.savedChanged, key: 'copies' });
  }

  function removeCopies(token: string) {
    if (state.saved?.token === token) bridge?.postMessage({ action: 'remove_copies', token });
    else offerChanged();
  }

  function copiesRemoved(r: Removed) {
    if (r.recovery) state.recovery = r.recovery;
    if (r.unavailable) showToast({ tone: 'warn', title: s.value.savedUnavailable, key: 'copies' });
    else if (r.changed) offerChanged();
    else if (r.failed) showToast({ tone: 'warn', title: s.value.savedFailed({ failed: r.failed }), key: 'copies' });
    else if (r.count) showToast({ tone: 'success', title: s.value.savedRemoved({ count: r.count, bytes: r.bytes }), key: 'copies' });
    else showToast({ tone: 'info', title: s.value.savedNothing, key: 'copies' });
  }

  /** Check again: the plugin retries loading what is missing and answers with a sync. */
  function recheck() {
    state.rechecking = true;
    bridge?.postMessage({ action: 'recheck' });
  }

  // Bridge injection may lag page creation. Reconnect with a read-only handshake, never replay work.
  function connect() {
    if (!bridge) {
      bridge = hostBridge();
      bridge?.onMessage(onMessage);
    }
    bridge?.postMessage({ action: 'hello' });
  }

  function retry() {
    const connected = !!bridge;
    state.retrying = true;
    retryAt = now();
    if ((pending || state.cancelling) && bridge) return poll(); // hello would finalize a ready job before its queued Cancel
    connect();
    if (!bridge) state.retrying = false;
    else if (connected) poll();
  }

  function poll() {
    if (document.hidden) return;
    if (!bridge) connect();
    else if (!pending && state.cancelling && job) {
      const id = job;
      bridge.postMessage({ action: 'cancel', job: id });
      bridge.postMessage({ action: 'poll', cancel: id });
    } else bridge.postMessage(pending ? { action: 'poll', request: pending.request } : { action: 'poll' });
  }

  function tick() {
    if (!alive) return;
    options.onTick?.();
    if (pending && !state.launchMissing && now() - pending.at >= SILENCE_MS) {
      // Release the form, but keep polling by request. A late ready job might still need Cancel.
      state.launchMissing = true;
      state.status = null;
      setBusy(false);
    }
    if (!document.hidden && now() - last >= SILENCE_MS && now() - retryAt > SILENCE_MS) {
      if (!state.offline) state.offlineAt = now();
      state.offline = true;
      state.retrying = false;
    }
    poll();
    timer = setTimeout(tick, state.busy ? BUSY_POLL_MS : IDLE_POLL_MS);
  }

  const onVisible = () => {
    if (!document.hidden) {
      last = now();
      poll();
    }
  };

  /** Call once the page is on screen: hello (the plugin may have been reloaded) and the polling loop. */
  function start() {
    options.onTick?.();
    document.addEventListener('visibilitychange', onVisible);
    window.addEventListener('focus', poll);
    connect();
    timer = setTimeout(tick, 1000);
  }

  function stop() {
    alive = false;
    if (timer !== undefined) clearTimeout(timer);
    document.removeEventListener('visibilitychange', onVisible);
    window.removeEventListener('focus', poll);
  }

  bridge?.onMessage(onMessage);

  return {
    state, lang, s, t, loading, ctxText, ctxProblem, ctxDetail, goLabel, fillLabel, staleText, missing, blockedText, blockedBy, empty, plateText, projectName, statusView, progress, hasCount, percent, countText, jobView, result,
    run, poll, rejectPaste, retryCleanup, setSpacing, setRotation, setCopies, setMargin, cancel, open, pathCopied, again, recheck, removeCopies, offerChanged, retry, start, stop, onMessage,
  };
}

export type Organizer = ReturnType<typeof createOrganizer>;
