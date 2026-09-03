<template>
  <main class="visualizer-shell">
    <section class="hero visualizer-hero">
      <div>
        <p class="eyebrow">CSCEDRL reinforcement learning</p>
        <h1>Training Visualizer & Replay</h1>
        <p class="lede">
          See whether PPO, SAC, and TD3 are actually improving as training runs.
          The same recorded frames stay available for replay after training ends.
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
          <span>Saved experiment run</span>
          <select v-model="selectedRunId" @change="selectRun(selectedRunId)">
            <option disabled value="">Select a run</option>
            <option v-for="(run, index) in runs" :key="run.runId" :value="run.runId">
              {{ runOptionLabel(run, index) }}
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
      <p v-else-if="runs.length > 1" class="run-history-note">
        {{ runs.length }} saved runs. The newest run is selected first; older or interrupted runs stay here for replay.
      </p>
    </section>

    <section class="panel learning-progress-panel">
      <div class="section-heading split-heading">
        <div>
          <p class="eyebrow">Learning change · {{ contextLabel }}</p>
          <h2>Improvement since this seed started</h2>
        </div>
        <span class="status">{{ progressReadiness }}</span>
      </div>
      <div class="improvement-grid">
        <article class="improvement-card">
          <span>Validation Sharpe</span>
          <strong>{{ transition(summary.firstSharpe, summary.latestSharpe, 3) }}</strong>
          <small :class="trendClass(summary.sharpeChange, summary.validationCount)">
            {{ trendText(summary.sharpeChange, summary.validationCount) }}
            <template v-if="summary.validationCount > 1"> · {{ signed(summary.sharpeChange, 3) }}</template>
          </small>
        </article>
        <article class="improvement-card">
          <span>Validation return</span>
          <strong>{{ percentTransition(summary.firstReturn, summary.latestReturn) }}</strong>
          <small :class="trendClass(summary.returnChange, summary.validationCount)">
            {{ trendText(summary.returnChange, summary.validationCount) }}
            <template v-if="summary.validationCount > 1"> · {{ signedPercentPoints(summary.returnChange) }}</template>
          </small>
        </article>
        <article class="improvement-card">
          <span>Validation drawdown</span>
          <strong>{{ percentTransition(summary.firstDrawdown, summary.latestDrawdown) }}</strong>
          <small :class="trendClass(summary.drawdownChange, summary.validationCount)">
            {{ trendText(summary.drawdownChange, summary.validationCount) }}
            <template v-if="summary.validationCount > 1"> · {{ signedPercentPoints(summary.drawdownChange) }} better</template>
          </small>
        </article>
        <article class="improvement-card">
          <span>Rolling reward</span>
          <strong>{{ transition(summary.firstMeanReward, summary.latestMeanReward, 5) }}</strong>
          <small :class="trendClass(summary.rewardChange, summary.samples)">
            {{ trendText(summary.rewardChange, summary.samples) }}
            <template v-if="summary.samples > 1"> · {{ signed(summary.rewardChange, 5) }}</template>
          </small>
        </article>
      </div>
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
        title="Validation Sharpe improvement"
        subtitle="Change from each seed's first validation check; above zero means improvement"
        :series="sharpeChangeSeries"
        y-title="Sharpe change from first check"
      />
      <MetricChart
        title="Reward trend improvement"
        subtitle="Change in the 100-step mean reward from each seed's first recorded frame"
        :series="rewardChangeSeries"
        y-title="Reward change from first frame"
      />
      <MetricChart
        title="Reward learning curve"
        subtitle="Rolling 100-step reward; higher or less negative is better"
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
  changeSeriesByContext,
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
const focusedEvents = computed(() => {
  const event = currentEvent.value
  if (!event?.algorithm || event.seed === null || event.seed === undefined) return visibleEvents.value
  return visibleEvents.value.filter(
    (candidate) => candidate.algorithm === event.algorithm && Number(candidate.seed) === Number(event.seed),
  )
})
const summary = computed(() => learningSummary(focusedEvents.value))
const latestReward = computed(() => latestValue(focusedEvents.value, 'latest_reward'))
const meanReward = computed(() => latestValue(focusedEvents.value, 'mean_reward_100'))
const portfolioValue = computed(() => latestValue(focusedEvents.value, 'portfolio_value'))
const drawdown = computed(() => latestValue(focusedEvents.value, 'drawdown'))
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

const sharpeChangeSeries = computed(() =>
  changeSeriesByContext(visibleEvents.value, 'sharpe_ratio', ['validation_evaluation']),
)
const rewardChangeSeries = computed(() =>
  changeSeriesByContext(visibleEvents.value, 'mean_reward_100', ['training_step']),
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
const isFiniteValue = (value) =>
  value !== null && value !== undefined && Number.isFinite(Number(value))
const transition = (first, latest, digits = 3) =>
  isFiniteValue(first) && isFiniteValue(latest)
    ? `${Number(first).toFixed(digits)} → ${Number(latest).toFixed(digits)}`
    : 'Waiting for data'
const percentTransition = (first, latest) =>
  isFiniteValue(first) && isFiniteValue(latest)
    ? `${percent(first)} → ${percent(latest)}`
    : 'Waiting for data'
const signedPercentPoints = (value) => {
  if (!isFiniteValue(value)) return '—'
  const points = Number(value) * 100
  return `${points >= 0 ? '+' : ''}${points.toFixed(2)} pp`
}
const trendText = (value, count) => {
  if (Number(count) < 2 || !isFiniteValue(value)) return 'Waiting for another observation'
  if (Number(value) > 1e-12) return 'Improving'
  if (Number(value) < -1e-12) return 'Worse'
  return 'Unchanged'
}
const trendClass = (value, count) => {
  if (Number(count) < 2 || !isFiniteValue(value)) return 'trend-neutral'
  if (Number(value) > 1e-12) return 'trend-positive'
  if (Number(value) < -1e-12) return 'trend-negative'
  return 'trend-neutral'
}
const progressReadiness = computed(() =>
  summary.value.validationCount > 1
    ? `${summary.value.validationCount} validation checks`
    : summary.value.validationCount === 1
      ? 'baseline recorded'
      : 'waiting for validation',
)
const runOptionLabel = (run, index) => {
  const state = run.stale ? 'interrupted' : run.status || 'unknown'
  return `${index === 0 ? 'NEWEST' : 'HISTORY'} · ${run.runId} · ${state}`
}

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
