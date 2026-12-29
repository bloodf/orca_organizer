<script setup lang="ts">
import Button from '@orca-plugins/ui-foundation/src/ui/Button.vue';
import InputNumber from '@orca-plugins/ui-foundation/src/ui/InputNumber.vue';
import Message from '@orca-plugins/ui-foundation/src/ui/Message.vue';
import RadioButton from '@orca-plugins/ui-foundation/src/ui/RadioButton.vue';
import { computed } from 'vue';
import { OuiDetails, OuiDisclosure, OuiHint, OuiIcon, OuiRequirement, OuiRequirementList } from '@orca-plugins/ui-foundation/src/components';
import { arrange, fill, warning } from '@orca-plugins/ui-foundation/src/icons';
import { localeOf } from '../messages';
import { MAX_COPIES, MAX_MARGIN, type Rotation } from '../protocol';
import { useOrganizer } from '../useOrganizer';
import SavedCopies from './SavedCopies.vue';

const { s, lang, state, goLabel, fillLabel, blockedBy, blockedText, ctxProblem, run, recheck, setSpacing, rejectPaste, setRotation, setCopies, setMargin } = useOrganizer();

const locale = computed(() => localeOf(lang.value));
// InputNumber takes only the locale's decimal sign and drops '.' where it groups thousands (de, es, pt-BR): "2.5" became 25.
// A point is always a decimal in a spacing, so a typed '.' becomes the locale's sign and a pasted "2.5" is read as 2.5.
// A lone separator is a decimal in every language: "1,5" pasted in English is 1.5, not 15.
const decimal = computed(() => new Intl.NumberFormat(locale.value).formatToParts(1.5).find((p) => p.type === 'decimal')?.value ?? '.');
function onDecimalKey(event: KeyboardEvent) {
  if (!['.', ','].includes(event.key) || event.key === decimal.value) return;
  event.preventDefault();
  event.stopPropagation();
  event.target?.dispatchEvent(new KeyboardEvent('keypress', { key: decimal.value, bubbles: true, cancelable: true }));
}
// Accept the whole value. A single comma or point is always decimal. With grouping,
// both delimiters must match the locale, and each group after the first has three digits.
function parseDecimal(text: string, margin: boolean): number {
  if (margin && !/^(?:\d+|\d*[.,]\d)$/.test(text)) return NaN;
  if (/^(?:\d+|\d*[.,]\d{1,3})$/.test(text)) return Number(text.replace(',', '.'));
  const parts = new Intl.NumberFormat(locale.value).formatToParts(12345.6);
  const group = parts.find((part) => part.type === 'group')?.value;
  if (!group) return NaN;
  const [whole, fraction, extra] = text.split(decimal.value);
  if (extra !== undefined || (fraction !== undefined && !/^\d{1,3}$/.test(fraction))) return NaN;
  const groups = whole.split(group.trim() ? group : /[ \u00a0\u202f]/);
  if (groups.length < 2 || !/^\d{1,3}$/.test(groups[0]) || groups.slice(1).some((g) => !/^\d{3}$/.test(g))) return NaN;
  return Number(groups.join('') + (fraction ? '.' + fraction : ''));
}
function onDecimalPaste(event: ClipboardEvent) {
  event.preventDefault();
  event.stopPropagation();
  const text = (event.clipboardData?.getData('text') ?? '').trim().replace(/\s*mm$/i, '');
  const margin = event.target instanceof HTMLInputElement && event.target.id === 'margin';
  const value = parseDecimal(text, margin);
  // InputNumber reads the DOM input on blur, which may happen before Vue updates the model.
  if (event.target instanceof HTMLInputElement) {
    event.target.value = Number.isFinite(value) && (!margin || value <= MAX_MARGIN) ? value.toLocaleString(locale.value) + ' mm' : '';
  }
  if (margin) setMargin(value);
  else if (Number.isFinite(value)) setSpacing(value);
  else rejectPaste();
}

// Reject out-of-range edits before InputNumber clamps them on blur or Enter.
function checkMargin(event: Event) {
  const input = event.target;
  if (!(input instanceof HTMLInputElement) || !input.value) return;
  const raw = input.value.replace(/\s*mm$/, '');
  const value = parseDecimal(raw, true);
  if (!Number.isFinite(value) || value > MAX_MARGIN) {
    input.value = '';
    setMargin(NaN);
  } else {
    input.value = raw.replace(/[.,]/, decimal.value) + ' mm';
  }
}

const rotations = computed<{ value: Rotation; label: string }[]>(() => [
  { value: 'auto', label: s.value.optAuto },
  { value: 'right', label: s.value.optRight },
  { value: 'keep', label: s.value.optKeep },
]);
// InputNumber puts the id on the real input; aria-describedby has to be added there.
const spacingPt = computed(() => ({
  pcInputText: { root: { 'aria-describedby': state.validation ? 'spacing-error spacing-help' : 'spacing-help' } },
}));
// A disabled action points at the one sentence that says why (a run in progress, no answer from the plugin, no project,
// nothing to arrange, a missing requirement: store `blockedBy`), after its own description.
// Dismissible notices can disappear while their reason still applies.
const reason = computed(() => {
  if (blockedBy.value === 'req-hint') return blockedText.value;
  if (blockedBy.value === 'context-problem') return ctxProblem.value;
  if (blockedBy.value === 'offline') return s.value.offline;
  return '';
});
const describedBy = (id: string) => [id, reason.value ? blockedBy.value + '-reason' : blockedBy.value].filter(Boolean).join(' ');
const off = computed(() => !!blockedBy.value);
// What Arrange and Fill need and could not be loaded. While everything is there the page says nothing about it.
const missingReqs = computed(() => state.requirements.filter((r) => r.status === 'missing'));
</script>

<template>
  <form class="form" novalidate @submit.prevent>
    <div class="oui-field" @keypress.capture="onDecimalKey" @paste.capture="onDecimalPaste">
      <label id="spacing-label" for="spacing">{{ s.spacingLabel }}</label>
      <InputNumber
        input-id="spacing"
        :model-value="state.spacing"
        :min="0"
        :step="0.5"
        :min-fraction-digits="0"
        :max-fraction-digits="3"
        :locale="locale"
        suffix=" mm"
        show-buttons
        :disabled="state.busy"
        :invalid="state.spacingInvalid"
        :pt="spacingPt"
        :title="s.spacingHelp"
        fluid
        @update:model-value="setSpacing"
      />
      <Message v-if="state.validation" id="spacing-error" severity="error" :closable="false">{{ state.pasteError ? s.spacingPasteErr : s.spacingErr }}</Message>
    </div>

    <span v-if="reason" :id="blockedBy + '-reason'" class="oui-sr">{{ reason }}</span>
    <div class="actions">
      <Button id="go" :label="goLabel" :disabled="off" :aria-describedby="describedBy('go-help')" :title="s.goHelp" @click="run('arrange')">
        <template #icon><OuiIcon :icon="arrange" :size="14" /></template>
      </Button>
      <Button id="fill" :label="fillLabel" severity="secondary" :disabled="off" :aria-describedby="describedBy('fill-help')" :title="s.fillHelp" @click="run('fill')">
        <template #icon><OuiIcon :icon="fill" :size="14" /></template>
      </Button>
    </div>

    <OuiDisclosure id="adv" class="more" :title="s.adv" :meta="s.advMeta">
      <div class="more-body">
        <fieldset class="rotation" aria-describedby="rotation-help">
          <legend id="rotation-label">{{ s.rotationLabel }}</legend>
          <OuiHint class="hint" :label="s.rotationLabel"><span id="rotation-help">{{ s.rotationHelp }}</span></OuiHint>
          <div v-for="option in rotations" :key="option.value" class="choice">
            <RadioButton :model-value="state.rotation" :input-id="'rotation-' + option.value" name="rotation" :value="option.value" :disabled="state.busy" @update:model-value="setRotation" />
            <label :for="'rotation-' + option.value">{{ option.label }}</label>
          </div>
        </fieldset>
        <div class="oui-field">
          <div class="labelled">
            <label for="copies">{{ s.copiesLabel }}</label>
            <OuiHint :label="s.copiesLabel"><span id="copies-help">{{ s.copiesHelp }}</span></OuiHint>
          </div>
          <InputNumber
            input-id="copies"
            :model-value="state.copies"
            :min="1"
            :max="MAX_COPIES"
            :max-fraction-digits="0"
            :use-grouping="false"
            :disabled="state.busy"
            :pt="{ pcInputText: { root: { 'aria-describedby': 'copies-help' } } }"
            :placeholder="s.copiesEmpty"
            show-buttons
            fluid
            @update:model-value="setCopies"
          />
        </div>
        <!-- Spacing is between parts (and from the edge); the margin is extra room along the bed edge for a skirt or brim. -->
        <div class="oui-field" @keypress.capture="onDecimalKey" @paste.capture="onDecimalPaste"
          @blur.capture="checkMargin" @keydown.enter.capture="checkMargin">
          <div class="labelled">
            <label for="margin">{{ s.marginLabel }}</label>
            <OuiHint :label="s.marginLabel"><span id="margin-help">{{ s.marginHelp }}</span></OuiHint>
          </div>
          <InputNumber
            input-id="margin"
            :model-value="state.margin"
            :min="0"
            :max="MAX_MARGIN"
            :step="1"
            :min-fraction-digits="0"
            :max-fraction-digits="1"
            :locale="locale"
            suffix=" mm"
            :disabled="state.busy"
            :invalid="state.marginInvalid"
            :pt="{ pcInputText: { root: { 'aria-describedby': state.marginInvalid ? 'margin-error margin-help' : 'margin-help' } } }"
            show-buttons
            fluid
            @update:model-value="setMargin"
          />
          <Message v-if="state.marginInvalid" id="margin-error" severity="error" :closable="false">{{ s.marginErr }}</Message>
        </div>
      </div>
    </OuiDisclosure>

    <!-- What each control does, once, for those who ask: the controls point here with aria-describedby. -->
    <OuiDisclosure id="help" class="more" :title="s.help">
      <div class="more-body">
        <p id="subtitle" class="oui-meta">{{ s.sub }}</p>
        <dl class="terms">
          <dt>{{ s.spacingLabel }}</dt>
          <dd id="spacing-help" class="oui-meta">{{ s.spacingHelp }}</dd>
          <dt>{{ goLabel }}</dt>
          <dd id="go-help" class="oui-meta">{{ s.goHelp }}</dd>
          <dt>{{ fillLabel }}</dt>
          <dd id="fill-help" class="oui-meta">{{ s.fillHelp }}</dd>
        </dl>
      </div>
    </OuiDisclosure>

    <!-- How many arranged copies the plugin's folder holds, and removing old ones after a confirmation. -->
    <SavedCopies class="more" />

    <!-- What Arrange and Fill need: on the page only while something is missing (the banner above the form points here). -->
    <section v-if="missingReqs.length" class="reqs" aria-labelledby="req">
      <h2 id="req" class="reqs-title">{{ s.req }}</h2>
      <!-- One Check again for the list; the import error of each row is behind its closed disclosure. -->
      <OuiRequirementList :check-label="state.rechecking ? s.reqChecking : s.reqCheck" :checking="state.rechecking" @check="recheck()">
        <div v-for="r in missingReqs" :key="r.id" class="req" :data-req="r.id">
          <OuiRequirement :name="r.name" :why="s.reqWhy" status="missing" :status-label="s.reqMissing" />
          <OuiDetails v-if="r.detail" :label="s.detailsLabel" :text="r.detail" :copy-label="s.detailsCopy" :copied-label="s.detailsCopied" />
        </div>
        <p class="oui-meta fix">{{ s.reqFix }}</p>
      </OuiRequirementList>
    </section>

    <!-- Why the controls are off during a run: the job block beside the form shows it; the sentence is their description. -->
    <p v-if="state.busy" id="busy-hint" class="oui-sr">{{ s.busyHint }}</p>
    <!-- The safety note is always on screen: what the spacing does not cover, and to check the plate before printing. -->
    <p id="foot" class="foot"><OuiIcon :icon="warning" :size="14" tone="warn" /><span>{{ s.foot }}</span></p>
  </form>
</template>

<style scoped>
.form { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--oui-s3); align-content: start; min-width: 0; }
.form p, .form label, .form legend, .form dt, .form dd { overflow-wrap: anywhere; }
.actions { display: grid; grid-template-columns: minmax(0, 1fr); gap: var(--oui-s2); }
/* The two things the page is for: larger than an ordinary control. */
/* A label that does not fit (200 % zoom in the dock) wraps between words: the name of an action is never cut. */
/* 14 px sits between the foundation's text-md (13) and text-lg (15); 15 px cuts "Preencher a placa" at 200 % zoom in the dock. */
.actions > .oui-btn { min-height: calc(var(--oui-control) + var(--oui-s2)); font-size: 14px; white-space: normal; }
/* A word longer than the button (Russian «Расставить» at 200 % zoom in the dock) is hyphenated by the page's language. */
.actions :deep(.oui-btn-label) { flex: 0 1 auto; min-width: 0; overflow-wrap: break-word; hyphens: auto; }
/* Keep the full Advanced and saved-copy summaries beside the title when they fit. */
.more :deep(.oui-disclosure-head) { flex-wrap: wrap; row-gap: 0; }
.more :deep(.oui-disclosure-meta) { flex: 0 1 auto; margin-inline-start: 0; overflow-wrap: anywhere; }
.more :deep(.oui-disclosure-title) { flex: 0 1 auto; hyphens: auto; }
/* Chrome otherwise drops the closed disclosure's help from aria-describedby when a second reason is present. */
#help:not([open])::details-content { display: none; }
/* Use the panel's available width, which excludes the dock scrollbar. */
#adv :deep(.oui-hint-bubble) { max-width: min(300px, 100cqi); overflow-wrap: anywhere; }
@container oui-page (max-width: 180px) {
  .more :deep(.oui-disclosure-head) { display: grid; grid-template-columns: auto minmax(0, 1fr); }
  .more :deep(.oui-disclosure-meta) { grid-column: 1 / -1; }
  .more :deep(.oui-disclosure-body) { padding-inline-start: 0; }
  .actions > .oui-btn { padding-inline: var(--oui-s1); }
  .actions :deep(.oui-icon) { display: none; }
}
.more + .more { margin-top: calc(-1 * var(--oui-s2)); }
.more-body { display: grid; gap: var(--oui-s3); }
.rotation { border: 0; margin: 0; padding: 0; min-width: 0; }
/* The (i) sits on the legend's line: a legend cannot be a flex item, so it floats and the hint follows it. */
.rotation legend { float: left; padding: 0; margin-inline-end: var(--oui-s1); font-size: var(--oui-text-sm); line-height: 22px; font-weight: 600; color: var(--oui-muted); }
.rotation > .choice { clear: both; padding-top: var(--oui-s2); }
.labelled { display: flex; align-items: center; gap: var(--oui-s1); min-width: 0; }
.choice { display: flex; align-items: flex-start; gap: var(--oui-s2); }
.terms { display: grid; gap: calc(var(--oui-s1) / 2); }
.reqs { display: grid; grid-template-columns: minmax(0, 1fr); padding-top: var(--oui-s3); border-top: 1px solid var(--oui-border); }
.reqs-title { font-weight: 650; }
/* The list is made for a settings panel (16 px inside); in the form its rows start on the form's own edge. */
.reqs :deep(:is(.oui-req, .oui-reqs-foot)) { padding-inline: 0; }
.req { display: grid; gap: calc(var(--oui-s1) / 2); min-width: 0; padding-bottom: var(--oui-s2); }
.req :deep(.oui-req) { padding-bottom: 0; }
.req :deep(.oui-req-side) { max-width: 100%; }
.fix { padding-block: var(--oui-s2); }
/* Read as a caution, not as fine print: the warning mark, and the text at full strength. */
.foot { display: flex; align-items: flex-start; gap: var(--oui-s1); font-size: var(--oui-text-sm); }
.foot > .oui-icon { flex: none; margin-top: calc(var(--oui-s1) / 2); }
.terms dt { font-weight: 600; }
.terms dd + dt { margin-top: var(--oui-s2); }
</style>
