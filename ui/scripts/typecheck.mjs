// vue-tsc over the panel. The foundation 6 ships its components as .vue sources, so this project's flags check them too,
// and 6.0.0 leaves two parameters unused (ui/InputNumber.vue, ui/Select.vue). Only that diagnostic (TS6133), only inside
// the foundation, is ignored; the panel's own code keeps noUnusedLocals and noUnusedParameters. Remove this script once
// the foundation fixes them.
import { spawnSync } from 'node:child_process';

const tsc = 'node_modules/@orca-plugins/ui-foundation/scripts/vue-tsc.mjs';
const run = spawnSync(process.execPath, [tsc, '--noEmit', '--pretty', 'false'], { encoding: 'utf8' });
const lines = `${run.stdout}${run.stderr}`.split('\n').filter(Boolean);
const left = lines.filter((l) => !/^node_modules\/@orca-plugins\/ui-foundation\/src\/.+: error TS6133: /.test(l));
// A failure that says nothing (a crash, a signal) is still a failure.
if (left.length || run.error || run.signal || (run.status !== 0 && !lines.length)) {
  console.error(left.join('\n') || run.error?.message || `vue-tsc ended with ${run.signal ?? run.status}`);
  process.exit(1);
}
