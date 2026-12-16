<script setup lang="ts">
import Button from '@orca-plugins/ui-foundation/src/ui/Button.vue';
import { ref, watch } from 'vue';
import { OuiConfirm, OuiDisclosure } from '@orca-plugins/ui-foundation/src/components';
import { useOrganizer } from '../useOrganizer';

// The arranged copies pile up in the plugin's folder (each run writes one). The page says how many and how big, and
// moves the confirmed set to a recovery folder. The plugin never deletes a saved copy by itself.
const { s, state, removeCopies, offerChanged } = useOrganizer();
const asking = ref(false);
const token = ref('');
function ask() {
  token.value = state.saved?.token ?? '';
  asking.value = !!token.value;
}
function confirm() {
  asking.value = false;
  removeCopies(token.value);
}
// A poll may replace an offer with the same counts and sizes. Close it and ask for a fresh review.
watch(() => state.saved?.token, (next) => {
  if (asking.value && token.value !== next) {
    asking.value = false;
    offerChanged();
  }
});
</script>

<template>
  <div v-if="state.savedUnavailable || state.saved?.count || state.recovery" class="saved-section">
    <p v-if="state.savedUnavailable" id="saved-unavailable" class="oui-meta" role="status">{{ s.savedUnavailable }}</p>
    <OuiDisclosure v-else-if="state.saved && state.saved.count > 0" id="saved" :title="s.savedTitle" :meta="s.savedMeta(state.saved)">
      <div class="saved-body">
        <p class="oui-meta">{{ s.savedText({ days: state.saved.days }) }}</p>
        <p v-if="state.saved.busy" class="oui-meta">{{ s.savedBusy }}</p>
        <Button v-else-if="state.saved.old > 0 && state.saved.token" id="saved-remove" class="saved-remove" type="button" severity="secondary" size="small"
          :label="s.savedRemove({ old: state.saved.old, days: state.saved.days })" @click="ask" />
        <p v-else id="saved-none" class="oui-meta">{{ s.savedNone({ days: state.saved.days }) }}</p>
      </div>
      <OuiConfirm v-model:visible="asking" class="saved-confirm" :title="s.savedConfirmTitle" :confirm-label="s.savedConfirm" :cancel-label="s.savedKeep" danger @confirm="confirm">
        <p>{{ s.savedConfirmText({ old: state.saved.old, bytes: state.saved.old_bytes, days: state.saved.days }) }}</p>
      </OuiConfirm>
    </OuiDisclosure>
    <p v-if="state.recovery" id="saved-recovery" class="oui-meta" role="status">{{ s.savedRecovery }}<br><code>{{ state.recovery }}</code></p>
  </div>
</template>

<style scoped>
.saved-section { display: grid; gap: var(--oui-s2); min-width: 0; }
.saved-body { display: grid; gap: var(--oui-s2); justify-items: start; min-width: 0; }
.saved-body p, #saved-recovery { overflow-wrap: anywhere; }
#saved-recovery code { user-select: text; }
/* A long label (German, Russian at 200 % zoom in the dock) wraps instead of leaving the panel. */
.saved-remove { white-space: normal; text-align: start; max-width: 100%; overflow-wrap: anywhere; }
</style>

<style>
/* Keep the recovery question and both actions in view. Only the warning needs to scroll.
   Below this size the Foundation can still scroll the whole dialog. */
@media (min-width: 140px) and (max-width: 240px) and (min-height: 210px) and (max-height: 320px) {
  .oui-dialog.saved-confirm[data-dlg] { max-width: 100%; max-height: 100%; }
  .orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-header { padding: 2px var(--oui-s1); }
  .orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-title { line-height: 1.2; }
  .orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-content { flex: 1 1 auto; min-height: 2.8em; overflow-y: auto; padding-block: 0; }
  .orca-ui .oui-dialog.saved-confirm[data-dlg] .oui-dialog-footer { padding: var(--oui-s1) var(--oui-s4); row-gap: var(--oui-s1); }
}
</style>
