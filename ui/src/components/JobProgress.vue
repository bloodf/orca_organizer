<script setup lang="ts">
import Button from '@orca-plugins/ui-foundation/src/ui/Button.vue';
import { OuiIcon, OuiJob, OuiStatus } from '@orca-plugins/ui-foundation/src/components';
import { x } from '@orca-plugins/ui-foundation/src/icons';
import { useOrganizer } from '../useOrganizer';

const { s, state, percent, jobView, countText, cancel } = useOrganizer();
</script>

<template>
  <!-- The status block while a run is busy: what is being arranged, how far, and Cancel under it. -->
  <section v-if="state.busy" id="job" class="job" :class="{ 'count-detail': percent == null }" :aria-label="s.barLabel">
    <OuiJob compact :name="jobView.name" :progress="percent" :progress-label="s.barLabel" :count="jobView.figure" :detail="jobView.detail" :progress-text="countText || undefined">
      <template #status><OuiStatus state="busy" :label="jobView.phase" /></template>
      <template #actions>
        <Button id="cancel" :label="state.cancelling ? s.cancelPending : s.cancel" severity="secondary" :aria-disabled="state.cancelling" :aria-busy="state.cancelling" fluid @click="cancel()">
          <template #icon><OuiIcon :icon="x" :size="14" /></template>
        </Button>
      </template>
    </OuiJob>
  </section>
</template>

<style scoped>
/* A Fill count must be readable. The shared card already truncates arbitrary project and part names. */
.count-detail :deep(.oui-job-detail) { white-space: normal; overflow-wrap: anywhere; }
.job :deep(.oui-btn) { white-space: normal; overflow-wrap: anywhere; }
.job :deep(.oui-job-status) { max-width: 100%; }
.job :deep(.oui-job-progress) { flex-wrap: wrap; }
/* 200 % zoom in the dock (140 px): the word is the action, the mark goes, so a long one such as "Abbrechen" is never cut. */
@media (max-width: 240px) { .job :deep(.oui-btn > .oui-icon) { display: none; } }
/* The card is the Result panel around it (App.vue): the right column keeps its shape from "nothing yet" to the result. */
.job { min-width: 0; overflow: hidden; }
</style>
