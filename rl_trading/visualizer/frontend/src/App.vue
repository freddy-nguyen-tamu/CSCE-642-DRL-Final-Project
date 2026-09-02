
<template>
  <main class="visualizer-shell">
    <section class="hero visualizer-hero">
      <div>
        <p class="eyebrow">CSCEDRL reinforcement learning</p>
        <h1>Training Visualizer & Replay</h1>
        <p class="lede">
          Watch PPO, SAC, and TD3 learn from reward signals, validation mistakes,
          portfolio outcomes, and repeated seeds. Every displayed frame comes from
          the append-only replay log and remains replayable after training ends.
        </p>
      </div>
      <div class="hero-actions">
        <span :class="['status', backendAvailable ? 'status-supported' : '']">
          {{ liveConnected ? 'LIVE' : backendAvailable ? 'READY / REPLAY' : 'CONNECTING' }}
        </span>
        <button type="button" @click="refreshRuns">Refresh runs</button>
      </div>
    </section>

    <section class="panel control-panel">
      <div class="control-grid">
        <label>
          <span>Experiment run</span>
          <select v-model="selectedRunId" @change="selectRun(selectedRunId)">
            <option disabled value="">Select a run</option>
            <option v-for="run in runs" :key="run.runId" :value="run.runId">
              {{ run.runId }} · {{ run.status || 'unknown' }}
            </option>
          </select>
        </label>
        <div class="control-readout">
          <span>Profile</span>
          <strong>{{ selectedRun?.profile || artifacts?.runManifest?.profile || '—' }}</strong>
        </div>
        <div class="control-readout">
          <span>Phase</span>
          <strong>{{ currentEvent?.phase || selectedRun?.currentPhase || '—' }}</strong>
        </div>
        <div class="control-readout">
          <span>Algorithm / seed</span>
          <strong>{{ contextLabel }}</strong>
        </div>
        <div class="control-readout">
          <span>Timestep</span>
          <strong>{{ formatInteger(currentEvent?.timestep ?? selectedRun?.currentTimestep) }}</strong>
        </div>
      </div>
      <p v-if="errorMessage" class="error-message">{{ errorMessage }}</p>
      <p v-else-if="backendAvailable && !runs.length" class="integration-message">
        Visualizer is ready. Waiting for the first training event.
      </p>
    </section>

    <section class="metric-grid">
      <article class="panel metric-card">
        <span>Recorded frames</span>
        <strong>{{ formatInteger(visibleEvents.length) }}</strong>
        <small>{{ formatInteger(events.length) }} total stored</small>
      </article>
      <article class="panel metric-card">
        <span>Latest reward</span>
        <strong>{{ formatNumber(latestReward, 5) }}</strong>
        <small>Immediate reinforcement signal</small>
      </article>
      <article class="panel metric-card">
        <span>100-step mean reward</span>
        <strong>{{ formatNumber(meanReward, 5) }}</strong>
        <small>Smoothed learning direction</small>
      </article>
      <article class="panel metric-card">
        <span>Best validation Sharpe</span>
        <strong>{{ formatNumber(summary.bestSharpe, 3) }}</strong>
        <small>First-to-best change {{ signed(summary.sharpeImprovement, 3) }}</small>
      </article>
      <article class="panel metric-card">
        <span>Negative-reward observations</span>
        <strong>{{ formatInteger(summary.negativeRewards) }}</strong>
        <small>Recorded mistakes / adverse steps</small>
      </article>
      <article class="panel metric-card">
        <span>Portfolio value</span>
        <strong>{{ money(portfolioValue) }}</strong>
        <small>Latest recorded training state</small>
      </article>
      <article class="panel metric-card">
        <span>Drawdown</span>
        <strong>{{ percent(drawdown) }}</strong>
        <small>Distance from prior portfolio peak</small>
      </article>
      <article class="panel metric-card">
        <span>Final claim</span>
        <strong class="metric-claim">{{ finalClaim }}</strong>
        <small>Frozen-test evidence only</small>
      </article>
    </section>

    <section class="panel replay-panel">
      <div class="section-heading split-heading">
        <div>
          <h2>Replay control</h2>
          <p>
            Scrub backward to inspect an earlier mistake, or play the complete
            learning record at a faster speed after training is finished.
          </p>
        </div>
        <div class="replay-actions">
          <button type="button" :disabled="!events.length" @click="toggleReplay">
            {{ isPlaying ? 'Pause' : 'Play' }}
          </button>
          <button type="button" :disabled="!events.length" @click="jumpToLive">
            Latest
          </button>
          <label class="speed-control">
            <span>Speed</span>
            <select v-model.number="playbackSpeed">
              <option :value="1">1×</option>
              <option :value="2">2×</option>
              <option :value="5">5×</option>
              <option :value="10">10×</option>
              <option :value="25">25×</option>
            </select>
          </label>
        </div>
      </div>
      <input
        class="timeline-slider"
        type="range"
        min="0"
        :max="Math.max(events.length - 1, 0)"
        v-model.number="frameIndex"
        :disabled="!events.length"
        @input="pauseReplay"
      />
      <div class="timeline-meta">
        <span>Sequence {{ currentEvent?.sequence ?? '—' }}</span>
        <span>{{ currentEvent?.event_type || 'No event selected' }}</span>
        <span>{{ formatTime(currentEvent?.occurred_at_utc) }}</span>
      </div>
    </section>

    <section class="chart-grid live-chart-grid">
      <MetricChart
        title="Reward learning curve"
        subtitle="Sparse telemetry; negative values are adverse reinforcement"
        :series="rewardSeries"
        y-title="Mean reward (100 observations)"
      />
      <MetricChart
        title="Validation Sharpe"
        subtitle="The selection signal; test data is not used here"
        :series="sharpeSeries"
        y-title="Sharpe ratio"
      />
      <MetricChart
        title="Validation return"
        :series="validationReturnSeries"
        y-title="Total return"
      />
      <MetricChart
        title="Validation drawdown"
        :series="validationDrawdownSeries"
        y-title="Maximum drawdown"
      />
      <MetricChart
        title="Training portfolio value"
        :series="portfolioSeries"
        y-title="Portfolio value"
      />
      <MetricChart
        title="Training turnover"
        :series="turnoverSeries"
        y-title="Turnover"
      />
      <MetricChart
        title="Target cash allocation"
        subtitle="How strongly the policy chooses to de-risk into cash"
        :series="cashTargetSeries"
        y-title="Cash weight"
      />
      <MetricChart
        title="Benchmark return encountered"
        subtitle="SPY return at the same environment steps"
        :series="benchmarkReturnSeries"
        y-title="SPY return"
      />
      <MetricChart
        title="Action dispersion"
        subtitle="Shows whether actions remain diffuse or become more decisive"
        :series="actionStdSeries"
        y-title="Action standard deviation"
      />
      <MetricChart
        title="Optimizer / critic losses"
        subtitle="Available metrics vary by PPO, SAC, and TD3"
        :series="lossSeries"
        y-title="Loss"
      />
    </section>

    <section class="panel">
      <div class="section-heading split-heading">
        <div>
          <h2>Evidence and integration</h2>
          <p>
            The final claim remains separate from development learning. Optional
            integrations can archive the replay to Azure or create a JIRA task.
          </p>
        </div>
        <div class="replay-actions">
          <button type="button" :disabled="!selectedRunId" @click="archiveSelectedRun">
            Archive replay to Azure
          </button>
          <button type="button" :disabled="!selectedRunId" @click="jiraSelectedRun">
            Create JIRA task
          </button>
          <a v-if="selectedRunId" class="button-link" :href="`/api/runs/${encodeURIComponent(selectedRunId)}/events.csv`">
            Export CSV
          </a>
        </div>
      </div>
      <div class="integration-grid">
        <article>
          <strong>SQL / Hibernate</strong>
          <p>Spring Data JPA indexes run and event metadata in H2 for responsive queries.</p>
        </article>
        <article>
          <strong>NoSQL</strong>
          <p>MongoDB mirroring is enabled only when a MongoDB URI is configured.</p>
        </article>
        <article>
          <strong>Apache Kafka</strong>
          <p>New telemetry can be published to a Kafka topic without coupling the trainer to Kafka.</p>
        </article>
        <article>
          <strong>Microsoft Azure</strong>
          <p>Completed replay and evidence files can be archived to Azure Blob Storage.</p>
        </article>
      </div>
      <p v-if="integrationMessage" class="integration-message">{{ integrationMessage }}</p>
    </section>

    <section class="panel event-panel">
      <div class="section-heading">
        <h2>Current replay frame</h2>
        <p>Raw recorded telemetry makes the visual layer auditable rather than decorative.</p>
      </div>
      <pre>{{ prettyCurrentEvent }}</pre>
    </section>
  </main>
</template>

<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import MetricChart from './components/MetricChart.vue'
import {
  archiveRun,
  createJiraIssue,
  getArtifacts,
  getReplay,
  listRuns,
  openEventStream,
} from './api'
import {
  appendUniqueEvent,
  latestValue,
  learningSummary,
  seriesByContext,
  visibleEventsAt,
} from './replay'

const runs = ref([])
const selectedRunId = ref('')
const artifacts = ref(null)
const events = ref([])
const frameIndex = ref(-1)
const isPlaying = ref(false)
const playbackSpeed = ref(5)
const liveConnected = ref(false)
const backendAvailable = ref(false)
const errorMessage = ref('')
const integrationMessage = ref('')
let stream = null
let timer = null
let runRefreshTimer = null

const selectedRun = computed(() =>
  runs.value.find((run) => run.runId === selectedRunId.value) || null,
)
const visibleEvents = computed(() => visibleEventsAt(events.value, frameIndex.value))
const currentEvent = computed(() => visibleEvents.value.at(-1) || null)
const summary = computed(() => learningSummary(visibleEvents.value))
const latestReward = computed(() => latestValue(visibleEvents.value, 'latest_reward'))
const meanReward = computed(() => latestValue(visibleEvents.value, 'mean_reward_100'))
const portfolioValue = computed(() => latestValue(visibleEvents.value, 'portfolio_value'))
const drawdown = computed(() => latestValue(visibleEvents.value, 'drawdown'))
const finalClaim = computed(
  () => artifacts.value?.finalSummary?.claim || 'Training / replay in progress',
)
const contextLabel = computed(() => {
  const event = currentEvent.value
  if (!event) return '—'
  if (!event.algorithm) return event.event_type || 'system'
  return `${String(event.algorithm).toUpperCase()} / seed ${event.seed ?? '—'}`
})
const prettyCurrentEvent = computed(() =>
  currentEvent.value ? JSON.stringify(currentEvent.value, null, 2) : 'No replay frame selected.',
)

const rewardSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'mean_reward_100', ['training_step']),
)
const sharpeSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'sharpe_ratio', ['validation_evaluation']),
)
const validationReturnSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'total_return', ['validation_evaluation']),
)
const validationDrawdownSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'maximum_drawdown', ['validation_evaluation']),
)
const portfolioSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'portfolio_value', ['training_step']),
)
const turnoverSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'turnover', ['training_step']),
)
const cashTargetSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'target_cash_weight', ['training_step']),
)
const benchmarkReturnSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'benchmark_return', ['training_step']),
)
const actionStdSeries = computed(() =>
  seriesByContext(visibleEvents.value, 'action_std', ['training_step']),
)
const lossSeries = computed(() => {
  const keys = [
    'train_loss',
    'train_actor_loss',
    'train_critic_loss',
    'train_value_loss',
    'train_policy_gradient_loss',
    'train_entropy_loss',
  ]
  return keys.flatMap((key) =>
    seriesByContext(visibleEvents.value, key, ['training_step', 'training_finished']).map(
      (series) => ({ ...series, label: `${series.label} · ${key.replace('train_', '')}` }),
    ),
  )
})

const formatInteger = (value) =>
  value === null || value === undefined || Number.isNaN(Number(value))
    ? '—'
    : Math.round(Number(value)).toLocaleString()
const formatNumber = (value, digits = 3) =>
  value === null || value === undefined || !Number.isFinite(Number(value))
    ? '—'
    : Number(value).toFixed(digits)
const signed = (value, digits = 3) => {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—'
  const number = Number(value)
  return `${number >= 0 ? '+' : ''}${number.toFixed(digits)}`
}
const percent = (value) =>
  value === null || value === undefined || !Number.isFinite(Number(value))
    ? '—'
    : `${(Number(value) * 100).toFixed(2)}%`
const money = (value) =>
  value === null || value === undefined || !Number.isFinite(Number(value))
    ? '—'
    : new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' }).format(Number(value))
const formatTime = (value) => (value ? new Date(value).toLocaleString() : '—')

const refreshRuns = async () => {
  try {
    runs.value = await listRuns()
    backendAvailable.value = true
    errorMessage.value = ''
    if (!selectedRunId.value && runs.value.length) {
      await selectRun(runs.value[0].runId)
    }
  } catch (error) {
    backendAvailable.value = false
    errorMessage.value = String(error.message || error)
  }
}

const closeStream = () => {
  stream?.close()
  stream = null
  liveConnected.value = false
}

const selectRun = async (runId) => {
  if (!runId) return
  closeStream()
  pauseReplay()
  errorMessage.value = ''
  selectedRunId.value = runId
  try {
    const [replay, runArtifacts] = await Promise.all([
      getReplay(runId),
      getArtifacts(runId),
    ])
    backendAvailable.value = true
    events.value = replay
    artifacts.value = runArtifacts
    frameIndex.value = Math.max(events.value.length - 1, 0)
    const after = events.value.at(-1)?.sequence || 0
    stream = openEventStream(
      runId,
      after,
      (event) => {
        const wasLatest = frameIndex.value >= events.value.length - 1
        events.value = appendUniqueEvent(events.value, event)
        if (wasLatest && !isPlaying.value) frameIndex.value = events.value.length - 1
        liveConnected.value = true
      },
      () => {
        liveConnected.value = false
      },
    )
    liveConnected.value = true
  } catch (error) {
    errorMessage.value = String(error.message || error)
  }
}

const pauseReplay = () => {
  isPlaying.value = false
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}
const toggleReplay = () => {
  if (isPlaying.value) {
    pauseReplay()
    return
  }
  if (!events.value.length) return
  if (frameIndex.value >= events.value.length - 1) frameIndex.value = 0
  isPlaying.value = true
  const interval = Math.max(40, 600 / playbackSpeed.value)
  timer = setInterval(() => {
    if (frameIndex.value >= events.value.length - 1) {
      pauseReplay()
    } else {
      frameIndex.value += 1
    }
  }, interval)
}
const jumpToLive = () => {
  pauseReplay()
  frameIndex.value = Math.max(events.value.length - 1, 0)
}

watch(playbackSpeed, () => {
  if (isPlaying.value) {
    pauseReplay()
    toggleReplay()
  }
})

const archiveSelectedRun = async () => {
  try {
    integrationMessage.value = JSON.stringify(await archiveRun(selectedRunId.value))
  } catch (error) {
    integrationMessage.value = String(error.message || error)
  }
}
const jiraSelectedRun = async () => {
  try {
    integrationMessage.value = JSON.stringify(await createJiraIssue(selectedRunId.value))
  } catch (error) {
    integrationMessage.value = String(error.message || error)
  }
}

onMounted(async () => {
  await refreshRuns()
  runRefreshTimer = setInterval(refreshRuns, 3000)
})
onBeforeUnmount(() => {
  closeStream()
  pauseReplay()
  if (runRefreshTimer) clearInterval(runRefreshTimer)
})
</script>
