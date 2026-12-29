// Shapes of the messages between the plugin (Python) and the panel. Python is the source of truth:
// shape_arrange.py `_Job.post`, `_Session.sync` and `_Session.on_message`.

export interface Ctx {
  plate: number | null;
  objects: number | null;
  name: string | null;
  problem: string | null;
}

export interface Cause {
  code: string;
  whole?: boolean;
  plate?: number;
  plates?: number;
  unit?: string;
  res?: number;
  spacing?: number;
  limit?: number;
  clearance?: number;
  margin?: number;
  max?: number;
  names?: string;
}

export type MsgCode =
  | 'reading'
  | 'progress'
  | 'cancelling'
  | 'cancelled'
  | 'saving'
  | 'failed'
  | 'save_failed'
  | 'start_failed'
  | 'done';

/** Structured twin of the English `text`. Fields depend on `code`. */
export interface JobMsg {
  code: MsgCode;
  stem?: string | null;
  plate?: number;
  action?: 'arrange' | 'fill';
  phase?: string;
  i?: number;
  n?: number | null;
  count?: number | null;
  subject?: string;
  cause?: Cause;
  detail?: string;
  remaining?: string;
  saveBusy?: boolean;
  placed?: number;
  added?: number;
  by_object?: Record<string, number>;
  limit?: boolean;
  max?: number;
  tower?: boolean;
  clearance?: number | null;
  keep?: boolean;
  right?: boolean;
  unplaced?: string[];
  open?: 'asked' | 'dirty' | 'later' | 'failed' | 'none';
}

export interface StaleRef {
  stem?: string | null;
  plate: number;
  action?: string;
}

/** A message from the plugin. Every field is optional: a poll answers with everything, a job post with part. */
export interface HostMessage {
  seq?: number;
  selection?: string;
  request?: string;
  sync?: boolean;
  start?: boolean;
  /** With a start_failed: the failure answers an Arrange or Fill request (other errors carry no flag). */
  start_error?: boolean;
  job?: string | null;
  busy?: boolean;
  text?: string;
  error?: boolean;
  done?: boolean;
  path?: string | null;
  msg?: JobMsg | null;
  ctx?: Ctx | null;
  context?: string | null;
  stale?: string | null;
  stale_ref?: StaleRef | null;
  lang?: string | null;
  relay?: string;
  /** The settings of the last run, kept by the plugin across sessions. */
  prefs?: Prefs | null;
  /** What Arrange and Fill need (shape_arrange.py `requirements()`); a missing one turns both off. */
  requirements?: Requirement[] | null;
  /** The arranged copies in the plugin's folder (shape_arrange.py `_Session.copies`); null while the folder is unknown. */
  copies?: Copies | null;
  /** The answer to remove_copies. */
  removed?: Removed;
}

export interface Copies {
  token?: string;
  busy?: boolean;
  count: number;
  bytes: number;
  /** Copies older than `days`, which the page offers to remove (never the open one or the last run's). */
  old: number;
  old_bytes: number;
  days: number;
}

export interface Removed {
  changed?: boolean;
  unavailable?: boolean;
  recovery?: string;
  count: number;
  bytes: number;
  failed: number;
}

export interface Requirement {
  id: string;
  name: string;
  status: 'ok' | 'missing' | 'unknown';
  version: string | null;
  /** Why it is missing: the import error. */
  detail: string | null;
}

/** Most copies one Fill adds (shape_arrange.py MAX_COPIES). */
export const MAX_COPIES = 300;

/** Widest band kept free along the bed edge, mm (shape_arrange.py MAX_MARGIN). */
export const MAX_MARGIN = 50;

export type Rotation = 'auto' | 'right' | 'keep';

export interface Prefs {
  spacing?: number;
  rotation?: Rotation;
  copies?: number;
  margin?: number;
}

export type OutMessage =
  | { action: 'hello' }
  | { action: 'poll'; request?: string; cancel?: string }
  | { action: 'recheck' }
  | { action: 'remove_copies'; token: string }
  | { action: 'arrange' | 'fill'; selection: string; plate: number; request: string; spacing: number; rotation: Rotation; copies?: number; margin?: number }
  | { action: 'cancel' | 'open' | 'finish' | 'retry_cleanup'; job: string | null };

/** The bridge the host injects into the page. */
export interface Bridge {
  postMessage(message: OutMessage): void;
  onMessage(handler: (message: HostMessage) => void): void;
}

declare global {
  // eslint-disable-next-line no-var
  var orca: Bridge | undefined;
}

export function hostBridge(): Bridge | null {
  const bridge = globalThis.orca;
  if (!bridge || typeof bridge.postMessage !== 'function' || typeof bridge.onMessage !== 'function') {
    return null;
  }
  return bridge;
}
