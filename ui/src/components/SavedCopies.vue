<script setup lang="ts">
import Button from 'primevue/button';
import { ref } from 'vue';
import { OuiConfirm, OuiDisclosure } from '@orca-plugins/ui-foundation/src/components';
import { useOrganizer } from '../useOrganizer';

// The arranged copies pile up in the plugin's folder (each run writes one). The page says how many and how big, and
// removes the old ones only after the user confirms; the plugin never removes a copy by itself.
const { s, state, removeCopies } = useOrganizer();
const asking = ref(false);
function confirm() {
  asking.value = false;
  removeCopies();
}
</script>

<template>
  <OuiDisclosure v-if="state.saved && state.saved.count > 0" id="saved" :title="s.savedTitle" :meta="s.savedMeta(state.saved)">
    <div class="saved-body">
      <p class="oui-meta">{{ s.savedText({ days: state.saved.days }) }}</p>
      <Button v-if="state.saved.old > 0" id="saved-remove" class="saved-remove" type="button" severity="secondary" size="small"
        :label="s.savedRemove({ old: state.saved.old, days: state.saved.days })" @click="asking = true" />
      <p v-else id="saved-none" class="oui-meta">{{ s.savedNone({ days: state.saved.days }) }}</p>
    </div>
    <OuiConfirm v-model:visible="asking" :title="s.savedConfirmTitle" :confirm-label="s.savedConfirm" :cancel-label="s.savedKeep" danger @confirm="confirm">
      <p>{{ s.savedConfirmText({ old: state.saved.old, bytes: state.saved.old_bytes, days: state.saved.days }) }}</p>
    </OuiConfirm>
  </OuiDisclosure>
</template>

<style scoped>
/* The count and size are the point of the header: they wrap under the title rather than being cut (the form's other
   disclosures cut their meta to one line). */
#saved :deep(.oui-disclosure-head) { flex-wrap: wrap; }
#saved :deep(.oui-disclosure-meta) { white-space: normal; overflow: visible; text-overflow: clip; overflow-wrap: anywhere; }
.saved-body { display: grid; gap: var(--oui-s2); justify-items: start; min-width: 0; }
.saved-body p { overflow-wrap: anywhere; }
/* A long label (German, Russian at 200 % zoom in the dock) wraps instead of leaving the panel. */
.saved-remove { white-space: normal; text-align: start; max-width: 100%; }
</style>
