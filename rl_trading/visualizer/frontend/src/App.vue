<template>
  <main class="visualizer-shell">
    <section class="hero visualizer-hero">
      <div class="hero-copy">
        <img class="hero-app-mark" src="/favicon-192x192.png" alt="" aria-hidden="true" width="72" height="72" />
        <p class="eyebrow">CSCEDRL reinforcement learning</p>
        <h1>Training Visualizer & Replay</h1>
        <p class="lede">Improve PPO, SAC, TD3.</p>
      </div>
      <div class="hero-actions">
        <button type="button" class="account-trigger" @click="openAuth">
          <span class="account-avatar account-icon" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="currentColor" width="15" height="15">
              <path d="M12 .8A11.2 11.2 0 0 0 8.46 22.62c.56.1.77-.24.77-.54v-2.09c-3.13.68-3.79-1.33-3.79-1.33-.52-1.32-1.26-1.67-1.26-1.67-1.03-.71.08-.69.08-.69 1.14.08 1.74 1.18 1.74 1.18 1.02 1.74 2.67 1.24 3.32.95.1-.73.4-1.24.72-1.53-2.5-.29-5.12-1.25-5.12-5.54 0-1.22.43-2.22 1.15-3.01-.12-.29-.5-1.43.11-2.98 0 0 .94-.3 3.08 1.15a10.7 10.7 0 0 1 5.61 0c2.14-1.45 3.07-1.15 3.07-1.15.62 1.55.24 2.69.12 2.98.72.79 1.15 1.79 1.15 3.01 0 4.3-2.63 5.24-5.13 5.52.41.35.77 1.02.77 2.05v3.02c0 .3.2.65.78.54A11.2 11.2 0 0 0 12 .8Z"/>
            </svg>
          </span>
          <span class="account-label">{{ auth.authenticated ? `@${auth.login}` : 'Log In' }}</span>
        </button>
        <div class="hero-utility-actions">
          <span :class="['status', backendAvailable ? 'status-supported' : '']">
            {{ liveConnected ? 'LIVE' : backendAvailable ? 'READY / REPLAY' : 'CONNECTING' }}
          </span>
          <button type="button" @click="refreshRuns">Refresh runs</button>
        </div>
      </div>
    </section>

    <div v-if="authOpen" class="access-modal-backdrop" @click.self="closeAuth">
      <section ref="modalPanel" class="access-modal" role="dialog" aria-modal="true"
        aria-labelledby="access-modal-title" tabindex="-1" @keydown="onModalKeydown">
        <div class="access-modal-topbar">
          <div class="access-modal-brand">
            <div class="access-modal-mark" aria-hidden="true">
              <img v-if="auth.authenticated" class="access-app-mark" src="/favicon-192x192.png" alt="" width="40" height="40" />
              <svg v-else viewBox="0 0 24 24" fill="currentColor" width="20" height="20"><path d="M12 .8A11.2 11.2 0 0 0 8.46 22.62c.56.1.77-.24.77-.54v-2.09c-3.13.68-3.79-1.33-3.79-1.33-.52-1.32-1.26-1.67-1.26-1.67-1.03-.71.08-.69.08-.69 1.14.08 1.74 1.18 1.74 1.18 1.02 1.74 2.67 1.24 3.32.95.1-.73.4-1.24.72-1.53-2.5-.29-5.12-1.25-5.12-5.54 0-1.22.43-2.22 1.15-3.01-.12-.29-.5-1.43.11-2.98 0 0 .94-.3 3.08 1.15a10.7 10.7 0 0 1 5.61 0c2.14-1.45 3.07-1.15 3.07-1.15.62 1.55.24 2.69.12 2.98.72.79 1.15 1.79 1.15 3.01 0 4.3-2.63 5.24-5.13 5.52.41.35.77 1.02.77 2.05v3.02c0 .3.2.65.78.54A11.2 11.2 0 0 0 12 .8Z"/></svg>
            </div>
            <p class="eyebrow access-modal-eyebrow">CSCEDRL · Research workspace</p>
          </div>
          <button type="button" class="access-modal-close" aria-label="Close dialog" @click="closeAuth">×</button>
        </div>
        <h2 id="access-modal-title">{{ auth.authenticated ? 'Manage research replays' : 'Collaborator sign in' }}</h2>
        <p class="access-modal-subtitle" v-if="!auth.authenticated">
          Training results are public to view. Sign in with your GitHub account to upload or permanently delete a run.
        </p>
        <p class="access-modal-subtitle" v-else>
          Signed in as <strong>@{{ auth.login }}</strong>.
        </p>
        <p v-if="authMessage" class="access-modal-message" role="alert">{{ authMessage }}</p>
        <template v-if="!auth.authenticated">
          <a v-if="auth.enabled" class="access-modal-primary" href="/api/auth/login">
            <svg aria-hidden="true" viewBox="0 0 24 24" fill="currentColor" width="19" height="19">
              <path d="M12 .8A11.2 11.2 0 0 0 8.46 22.62c.56.1.77-.24.77-.54v-2.09c-3.13.68-3.79-1.33-3.79-1.33-.52-1.32-1.26-1.67-1.26-1.67-1.03-.71.08-.69.08-.69 1.14.08 1.74 1.18 1.74 1.18 1.02 1.74 2.67 1.24 3.32.95.1-.73.4-1.24.72-1.53-2.5-.29-5.12-1.25-5.12-5.54 0-1.22.43-2.22 1.15-3.01-.12-.29-.5-1.43.11-2.98 0 0 .94-.3 3.08 1.15a10.7 10.7 0 0 1 5.61 0c2.14-1.45 3.07-1.15 3.07-1.15.62 1.55.24 2.69.12 2.98.72.79 1.15 1.79 1.15 3.01 0 4.3-2.63 5.24-5.13 5.52.41.35.77 1.02.77 2.05v3.02c0 .3.2.65.78.54A11.2 11.2 0 0 0 12 .8Z"/>
            </svg>
            Continue with GitHub
          </a>
          <p v-else class="access-modal-setup">GitHub sign-in is not configured yet. The project owner must add the GitHub application secrets to Cloudflare.</p>
          <div class="access-modal-assurance">
            <span class="access-status-dot"></span>
            Read-only browsing stays public · GitHub write access is required for changes
          </div>
        </template>
        <template v-else>
          <div class="access-manager">
            <div ref="uploadSection" class="access-manager-section">
              <div class="access-manager-heading">
                <div><strong>Upload an experiment</strong><small>Select a replay folder or its JSONL and manifest files</small></div>
              </div>
              <div class="access-manager-buttons">
                <button type="button" class="access-modal-primary access-manager-button" :disabled="authBusy" @click="folderInput?.click()">Choose experiment folder</button>
                <button type="button" :disabled="authBusy" @click="filesInput?.click()">Choose replay files</button>
              </div>
              <input ref="folderInput" class="access-file-input" type="file" webkitdirectory multiple @change="onUploadFiles" aria-label="Choose experiment folder"/>
              <input ref="filesInput" class="access-file-input" type="file" accept=".jsonl,.json" multiple @change="onUploadFiles" aria-label="Choose replay files"/>
              <small class="access-manager-tip">Choose a folder containing <code>replay/events.jsonl</code>. For large runs, use the GitHub CLI publisher.</small>
              <p v-if="uploadProgress" class="access-modal-status" aria-live="polite">{{ uploadProgress }}</p>
            </div>
            <div class="access-manager-section access-danger-section">
              <div class="access-manager-heading">
                <div><strong>Delete a published run</strong><small>Permanent removal of the run and all recorded frames</small></div>
              </div>
              <label class="access-delete-label" for="managed-run">Published experiment</label>
              <select id="managed-run" v-model="managedRunId" class="access-delete-input" @change="deleteConfirmation = ''">
                <option value="">Choose a run</option>
                <option v-for="run in runs" :key="run.runId" :value="run.runId">{{ run.runId }}</option>
              </select>
              <template v-if="managedRunId">
                <p class="access-delete-target">{{ managedRunId }}</p>
                <label class="access-delete-label" for="delete-run-confirm">Type the exact run ID to confirm</label>
                <input id="delete-run-confirm" v-model="deleteConfirmation" class="access-delete-input" autocomplete="off" spellcheck="false" :placeholder="managedRunId"/>
                <button type="button" class="access-danger-button" :disabled="authBusy || deleteConfirmation !== managedRunId" @click="confirmDeleteRun">Delete selected run permanently</button>
              </template>
            </div>
          </div>
          <div class="access-modal-footer">
            <span>Verified GitHub collaborator · @{{ auth.login }}</span>
            <button type="button" :disabled="authBusy" @click="signOut">Sign out</button>
          </div>
        </template>
      </section>
    </div>

    <div v-if="workflowOpen" class="access-modal-backdrop" @click.self="closeWorkflow">
      <section ref="workflowPanel" class="access-modal workflow-modal" role="dialog" aria-modal="true"
        aria-labelledby="workflow-modal-title" tabindex="-1" @keydown="onWorkflowKeydown">
        <div class="access-modal-topbar">
          <div class="access-modal-brand">
            <div class="access-modal-mark" aria-hidden="true">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                <path d="M4 6.5h16"/><path d="M7 10.5 10 13l-3 2.5"/><path d="M12.5 15.5h4"/><rect x="3" y="4" width="18" height="16" rx="2"/>
              </svg>
            </div>
            <p class="eyebrow access-modal-eyebrow">CSCEDRL · Local workflow</p>
          </div>
          <button type="button" class="access-modal-close" aria-label="Close dialog" @click="closeWorkflow">×</button>
        </div>
        <h2 id="workflow-modal-title">Train and run on local</h2>
        <p class="access-modal-subtitle">Copy the command below to clone, install, launch the visualizer, and start a local training run.</p>
        <div class="workflow-actions">
          <button type="button" class="access-modal-primary workflow-copy" @click="copyWorkflowCommand">
            <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" width="18" height="18">
              <rect x="9" y="9" width="10" height="10" rx="1.8"/>
              <rect x="5" y="5" width="10" height="10" rx="1.8"/>
            </svg>
            {{ workflowCopied ? 'Copied' : 'Copy command' }}
          </button>
        </div>
        <pre class="workflow-command">{{ localSetupCommand }}</pre>
      </section>
    </div>

    <section class="panel run-toolbar-panel" aria-label="Saved replay navigation">
      <label class="run-toolbar-select">
        <span>Saved experiment run</span>
        <select v-model="selectedRunId" @change="selectRun(selectedRunId)">
          <option value="">Select a run</option>
          <option v-for="(run, index) in runs" :key="run.runId" :value="run.runId">
            {{ runOptionLabel(run, index) }}
          </option>
        </select>
      </label>
      <button type="button" class="run-toolbar-playback"
        :disabled="!events.length" :aria-label="isPlaying ? 'Pause replay' : 'Play replay'"
        :aria-pressed="isPlaying" aria-keyshortcuts="Space"
        :title="isPlaying ? 'Pause replay (Space)' : 'Play replay (Space)'"
        @click="toggleReplay">
        <svg v-if="isPlaying" aria-hidden="true" viewBox="0 0 24 24" fill="currentColor">
          <rect x="6" y="4" width="4.5" height="16" rx="1"/>
          <rect x="13.5" y="4" width="4.5" height="16" rx="1"/>
        </svg>
        <svg v-else aria-hidden="true" viewBox="0 0 24 24" fill="currentColor">
          <path d="M7 3.5a1.3 1.3 0 0 1 1.98-1.1l12.03 8.5a1.35 1.35 0 0 1 0 2.2l-12.03 8.5A1.3 1.3 0 0 1 7 20.5Z"/>
        </svg>
        <span>{{ isPlaying ? 'Pause' : 'Play' }}</span>
      </button>
      <div class="run-toolbar-timestep" aria-live="polite" aria-label="Current replay timestep">
        <span class="run-toolbar-clock" aria-hidden="true">🕒</span>
        <span class="run-toolbar-timestep-label">Timestep</span>
        <strong>{{ formatInteger(currentEvent?.timestep ?? selectedRun?.currentTimestep) }}</strong>
      </div>
    </section>
    <p v-if="errorMessage" class="run-toolbar-feedback error-message" role="alert">{{ errorMessage }}</p>
    <p v-else-if="backendAvailable && !runs.length" class="run-toolbar-feedback integration-message">
      No published runs yet. Log in to upload a local training run.
    </p>

    <button type="button" :class="['run-sidebar-toggle', { 'run-sidebar-toggle-open': sidebarOpen }]"
      :aria-label="sidebarOpen ? 'Close metrics sidebar' : 'Open metrics sidebar'"
      :aria-expanded="sidebarOpen" aria-controls="run-sidebar"
      :title="sidebarOpen ? 'Hide metric trends' : 'Show metric trends'" @click="sidebarOpen = !sidebarOpen">
      <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"
        stroke-linecap="round" stroke-linejoin="round">
        <path :d="sidebarOpen ? 'm9 5 7 7-7 7' : 'm15 5-7 7 7 7'" />
      </svg>
    </button>
    <div v-if="sidebarOpen" class="run-sidebar-scrim" aria-hidden="true" @click="sidebarOpen = false"></div>
    <aside v-if="sidebarOpen" id="run-sidebar" class="run-sidebar" aria-label="All recorded metric trends" @keydown.esc="sidebarOpen = false">
      <div class="run-sidebar-heading">
        <p class="eyebrow">Training results</p>
        <h2>Metrics at a glance</h2>
        <p v-if="selectedRunId" class="run-sidebar-context">{{ contextLabel }}</p>
        <div v-if="selectedRunId" class="trend-overview-totals" aria-label="Trend counts">
          <span class="trend-overview-total trend-negative">{{ overviewCounts.worsening }} worsening</span>
          <span class="trend-overview-total trend-positive">{{ overviewCounts.improving }} improving</span>
        </div>
      </div>
      <div class="run-sidebar-content">
        <div class="trend-overview-strip" role="region" aria-label="Recorded metrics, worsening first" tabindex="0">
          <article v-for="item in overviewItems" :key="item.id"
            :class="['trend-overview-tile', statusClass(item.status), { 'trend-overview-highlight': item.highlight }]"
            :title="item.title">
            <span class="trend-overview-label">{{ item.label }}</span>
            <strong class="trend-overview-value">{{ item.value }}</strong>
            <small class="trend-overview-direction">{{ item.statusLabel }}</small>
          </article>
          <p v-if="!overviewItems.length" class="trend-overview-empty">Select a saved run above to inspect its metrics.</p>
        </div>
      </div>
    </aside>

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
            <template v-if="summary.validationCount > 1"> · {{ qualityPercentPointChange(summary.drawdownChange) }}</template>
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
        <small :class="statusClass(trainingTrend('latest_reward')?.status)">
          {{ trainingTrend('latest_reward')?.label || 'Waiting for trend data' }}
        </small>
      </article>
      <article class="panel metric-card">
        <span>100-step mean reward</span>
        <strong>{{ formatNumber(meanReward, 5) }}</strong>
        <small :class="statusClass(trainingTrend('mean_reward_100')?.status)">
          {{ trainingTrend('mean_reward_100')?.label || 'Waiting for trend data' }}
        </small>
      </article>
      <article class="panel metric-card">
        <span>Best eligible validation Sharpe</span>
        <strong>{{ formatNumber(summary.bestEligibleSharpe, 3) }}</strong>
        <small :class="statusClass(validationTrend('sharpe_ratio')?.status)">
          {{ validationTrend('sharpe_ratio')?.label || 'Waiting for validation trend' }} · {{ summary.eligibleValidationCount }} eligible checks
        </small>
      </article>
      <article class="panel metric-card">
        <span>Negative-reward observations</span>
        <strong>{{ formatInteger(summary.negativeRewards) }}</strong>
        <small :class="statusClass(negativeRewardTrend.status)">
          Recent negative-step rate · {{ negativeRewardTrend.label }}
        </small>
      </article>
      <article class="panel metric-card">
        <span>Portfolio value</span>
        <strong>{{ money(portfolioValue) }}</strong>
        <small :class="statusClass(trainingTrend('portfolio_value')?.status)">
          {{ trainingTrend('portfolio_value')?.label || 'Waiting for trend data' }}
        </small>
      </article>
      <article class="panel metric-card">
        <span>Drawdown</span>
        <strong>{{ percent(drawdown) }}</strong>
        <small :class="statusClass(trainingTrend('drawdown')?.status)">
          {{ trainingTrend('drawdown')?.label || 'Waiting for trend data' }}
        </small>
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
        :trends="sharpeChangeTrends"
        y-title="Sharpe change from first check"
      />
      <MetricChart
        title="Reward trend improvement"
        subtitle="Change in the 100-step mean reward from each seed's first recorded frame"
        :series="rewardChangeSeries"
        :trends="rewardChangeTrends"
        y-title="Reward change from first frame"
      />
      <MetricChart
        title="Reward learning curve"
        subtitle="Rolling 100-step reward; higher or less negative is better"
        :series="rewardSeries"
        :trends="rewardTrends"
        y-title="Mean reward (100 observations)"
      />
      <MetricChart
        title="Validation Sharpe"
        subtitle="The selection signal; test data is not used here"
        :series="sharpeSeries"
        :trends="sharpeTrends"
        y-title="Sharpe ratio"
      />
      <MetricChart
        title="Validation return"
        :series="validationReturnSeries"
        :trends="validationReturnTrends"
        y-title="Total return"
      />
      <MetricChart
        title="Validation drawdown"
        :series="validationDrawdownSeries"
        :trends="validationDrawdownTrends"
        y-title="Maximum drawdown"
      />
      <MetricChart
        title="Training portfolio value"
        :series="portfolioSeries"
        :trends="portfolioTrends"
        y-title="Portfolio value"
      />
      <MetricChart
        title="Training turnover"
        :series="turnoverSeries"
        :trends="turnoverTrends"
        y-title="Turnover"
      />
      <MetricChart
        title="Target cash allocation"
        subtitle="How strongly the policy chooses to de-risk into cash"
        :series="cashTargetSeries"
        :trends="cashTargetTrends"
        y-title="Cash weight"
      />
      <MetricChart
        title="Benchmark return encountered"
        subtitle="SPY return at the same environment steps"
        :series="benchmarkReturnSeries"
        :trends="benchmarkReturnTrends"
        y-title="SPY return"
      />
      <MetricChart
        title="Action dispersion"
        subtitle="Shows whether actions remain diffuse or become more decisive"
        :series="actionStdSeries"
        :trends="actionStdTrends"
        y-title="Action standard deviation"
      />
      <MetricChart
        title="Optimizer / critic losses"
        subtitle="Available metrics vary by PPO, SAC, and TD3"
        :series="lossSeries"
        :trends="lossTrends"
        y-title="Loss"
      />
    </section>

    <section class="panel metric-trend-panel">
      <div class="section-heading">
        <h2>Every recorded metric trend</h2>
        <p>Green = improving · Red = worsening · Gray = context only.</p>
      </div>
      <div class="table-wrap">
        <table class="trend-table">
          <thead>
            <tr>
              <th>Metric</th>
              <th>Current</th>
              <th>Trend</th>
              <th>Recent evidence</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in metricTrends" :key="`${row.group}-${row.key}`">
              <td><strong>{{ row.group }} · {{ row.metricLabel }}</strong></td>
              <td>{{ formatMetricValue(row) }}</td>
              <td>
                <span :class="['trend-badge', statusClass(row.status)]">{{ row.label }}</span>
              </td>
              <td>{{ trendEvidence(row) }}</td>
            </tr>
            <tr v-if="!metricTrends.length">
              <td colspan="4">Waiting for recorded training or validation metrics.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="panel quick-actions-panel">
      <div class="section-heading split-heading">
        <div>
          <h2>Workflow</h2>
          <p>Local train → log in → upload a run.</p>
        </div>
        <div class="replay-actions">
          <button type="button" :disabled="!events.length" @click="exportSelectedRun">
            Export replay CSV
          </button>
        </div>
      </div>
      <ol class="workflow-steps">
        <li>
          <button type="button" class="workflow-link" @click="openWorkflow">Train and run on local</button>
        </li>
        <li>
          <button type="button" class="workflow-link" @click="openAuth()">Log in</button>
        </li>
        <li>
          <button type="button" class="workflow-link" @click="openUpload">Upload training results</button>
        </li>
      </ol>
    </section>

    <section class="panel event-panel">
      <div class="section-heading">
        <h2>Current replay frame</h2>
      </div>
      <pre>{{ prettyCurrentEvent }}</pre>
    </section>
  </main>
</template>

<script setup>
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import MetricChart from './components/MetricChart.vue'
import { publishFiles } from './browserPublish.js'
import {
  downloadReplayCsv,
  deletePublishedRun,
  getAuthStatus,
  signOutGithub,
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
  metricTrendRows,
  seriesByContext,
  summarizeTrend,
  trendsForSeries,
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
const auth = ref({ enabled: false, authenticated: false, login: null })
const authOpen = ref(false)
const sidebarOpen = ref(false)
const workflowOpen = ref(false)
const authBusy = ref(false)
const authMessage = ref('')
const uploadProgress = ref('')
const deleteConfirmation = ref('')
const managedRunId = ref('')
const modalPanel = ref(null)
const workflowPanel = ref(null)
const uploadSection = ref(null)
const filesInput = ref(null)
const folderInput = ref(null)
let previousFocus = null
const workflowCopied = ref(false)
const authTarget = ref('')
const localSetupCommand = `bash <<'CSCEDRL_LOCAL'
set -Eeuo pipefail

ROOT="$PWD"
REPO="$ROOT/CSCE-642-DRL-Final-Project"

if [ -d "$ROOT/.git" ] && [ -f "$ROOT/run_rl.py" ]; then
  REPO="$ROOT"
elif [ ! -d "$REPO/.git" ]; then
  git clone https://github.com/freddy-nguyen-tamu/CSCE-642-DRL-Final-Project.git "$REPO"
fi

cd "$REPO"

if ! command -v git >/dev/null || ! command -v python3 >/dev/null || ! command -v java >/dev/null || ! command -v node >/dev/null || ! command -v npm >/dev/null || ! command -v mvn >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y git python3 python3-venv python3-pip openjdk-17-jdk nodejs npm maven
fi

if [ ! -x rl_trading/.venv/bin/python ]; then
  python3 -m venv rl_trading/.venv
fi

PYTHON="$REPO/rl_trading/.venv/bin/python"
"$PYTHON" -m pip install -r rl_trading/requirements.txt

export VISUALIZER_INGEST_URL="http://127.0.0.1:8080/api/ingest"
export VISUALIZER_KAFKA_ENABLED="false"
export VISUALIZER_MONGODB_URI=""

"$PYTHON" rl_trading/visualizer/start_visualizer.py --background

RUN_ID="local_$(date -u +%Y%m%dT%H%M%SZ)_$RANDOM"
"$PYTHON" run_rl.py --run-id "$RUN_ID" --profile laptop --no-visualizer || true

printf '\nOpen http://localhost:5173 and choose your run.\n'
CSCEDRL_LOCAL`

let stream = null
let timer = null
let runRefreshTimer = null

// Local development keeps live SSE and run polling.
// Cloudflare production is replay-only, backed by MongoDB Atlas.
const liveMode =
  import.meta.env.DEV
  || import.meta.env.VITE_LIVE_MODE === 'true'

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
const metricTrends = computed(() => metricTrendRows(focusedEvents.value))
const trendForGroup = (group, key) =>
  metricTrends.value.find((row) => row.group === group && row.key === key) || null
const trainingTrend = (key) => trendForGroup('Training', key)
const validationTrend = (key) => trendForGroup('Validation', key)
const negativeRewardTrend = computed(() =>
  summarizeTrend(
    focusedEvents.value
      .filter((event) => event.event_type === 'training_step' && Number.isFinite(Number(event.latest_reward)))
      .map((event) => (Number(event.latest_reward) < 0 ? 1 : 0)),
    { direction: 'lower', minPoints: 8 },
  ),
)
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
      (series) => ({
        ...series,
        metricKey: key,
        label: `${series.label} · ${key.replace('train_', '')}`,
      }),
    ),
  )
})

const sharpeChangeTrends = computed(() => trendsForSeries(sharpeChangeSeries.value, { direction: 'higher', minPoints: 3 }))
const rewardChangeTrends = computed(() => trendsForSeries(rewardChangeSeries.value, { direction: 'higher', minPoints: 8 }))
const rewardTrends = computed(() => trendsForSeries(rewardSeries.value))
const sharpeTrends = computed(() => trendsForSeries(sharpeSeries.value))
const validationReturnTrends = computed(() => trendsForSeries(validationReturnSeries.value))
const validationDrawdownTrends = computed(() => trendsForSeries(validationDrawdownSeries.value))
const portfolioTrends = computed(() => trendsForSeries(portfolioSeries.value))
const turnoverTrends = computed(() => trendsForSeries(turnoverSeries.value))
const cashTargetTrends = computed(() => trendsForSeries(cashTargetSeries.value))
const benchmarkReturnTrends = computed(() => trendsForSeries(benchmarkReturnSeries.value))
const actionStdTrends = computed(() => trendsForSeries(actionStdSeries.value))
const lossTrends = computed(() => trendsForSeries(lossSeries.value))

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
const qualityPercentPointChange = (value) => {
  if (!isFiniteValue(value)) return '—'
  const magnitude = Math.abs(Number(value) * 100).toFixed(2)
  if (Number(value) > 1e-12) return `${magnitude} pp better`
  if (Number(value) < -1e-12) return `${magnitude} pp worse`
  return 'unchanged'
}
const statusClass = (status) => {
  if (status === 'improving') return 'trend-positive'
  if (status === 'worsening') return 'trend-negative'
  return 'trend-neutral'
}
const formatMetricValue = (row) => {
  if (!row || !isFiniteValue(row.current)) return '—'
  if (['portfolio_value', 'cash', 'transaction_cost'].includes(row.key)) return money(row.current)
  if (['total_return', 'maximum_drawdown', 'drawdown', 'target_cash_weight', 'benchmark_return', 'train_clip_fraction'].includes(row.key)) return percent(row.current)
  return formatNumber(row.current, Math.abs(Number(row.current)) < 0.01 ? 5 : 3)
}
const trendEvidence = (row) => {
  if (!row) return 'Waiting for data'
  if (row.status === 'waiting') return row.label
  if (row.status === 'context') return `${row.metricLabel} has no fixed better direction; ${row.points} recent points recorded`
  if (!isFiniteValue(row.firstMean) || !isFiniteValue(row.lastMean)) return `${row.points} recent points recorded`
  const before = formatNumber(row.firstMean, 5)
  const after = formatNumber(row.lastMean, 5)
  return `Recent-window average ${before} → ${after} across ${row.points} points`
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
// Complete compact overview of recorded scalar metrics, without duplicate
// headline numbers or explanatory evidence. Worst trends are visible first.
const overviewItems = computed(() => {
  if (!selectedRunId.value) return []
  const priority = { worsening: 0, improving: 1, stable: 2, waiting: 3, context: 4 }
  const highlighted = new Set(['sharpe_ratio', 'total_return', 'maximum_drawdown', 'mean_reward_100'])
  return metricTrends.value.map(row => ({
    id: `metric-${row.group}-${row.key}`,
    label: `${row.group === 'Training' ? 'Train' : row.group === 'Validation' ? 'Val' : row.group} · ${row.metricLabel}`,
    value: formatMetricValue(row),
    status: row.status,
    statusLabel: row.status === 'worsening' ? 'Worsening'
      : row.status === 'improving' ? 'Improving'
      : row.status === 'waiting' ? 'Waiting'
      : row.status === 'stable' ? 'Stable' : 'Context',
    title: `${row.group} · ${row.metricLabel}`,
    highlight: highlighted.has(row.key),
  })).sort((a, b) =>
    (priority[a.status] ?? 4) - (priority[b.status] ?? 4),
  )
})
const overviewCounts = computed(() => ({
  improving: overviewItems.value.filter(item => item.status === 'improving').length,
  worsening: overviewItems.value.filter(item => item.status === 'worsening').length,
}))

const progressReadiness = computed(() =>
  summary.value.validationCount > 1
    ? `${summary.value.validationCount} validation checks · ${summary.value.eligibleValidationCount} selection-eligible`
    : summary.value.validationCount === 1
      ? 'baseline recorded'
      : 'waiting for validation',
)
const runOptionLabel = (run, index) => {
  const state = run.stale ? 'interrupted' : run.status || 'unknown'
  return `${index === 0 ? 'NEWEST' : 'HISTORY'} · ${run.runId} · ${state}`
}

const trapModalFocus = (event, panel, close) => {
  if (event.key === 'Escape') { event.preventDefault(); close(); return }
  if (event.key !== 'Tab' || !panel) return
  const focusable = [...panel.querySelectorAll('a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled)')]
    .filter(el => el.getClientRects().length)
  if (!focusable.length) { event.preventDefault(); panel.focus(); return }
  const first = focusable[0]
  const last = focusable.at(-1)
  if (document.activeElement === panel) {
    event.preventDefault()
    ;(event.shiftKey ? last : first).focus()
  } else if (event.shiftKey && document.activeElement === first) {
    event.preventDefault(); last.focus()
  } else if (!event.shiftKey && document.activeElement === last) {
    event.preventDefault(); first.focus()
  }
}

const refreshRuns = async () => {
  try {
    runs.value = await listRuns()
    backendAvailable.value = true
    errorMessage.value = ''
    if (selectedRunId.value && !runs.value.some((run) => run.runId === selectedRunId.value)) {
      closeStream()
      pauseReplay()
      selectedRunId.value = ''
      events.value = []
      artifacts.value = null
      frameIndex.value = -1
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
  if (!runId) {
    closeStream()
    pauseReplay()
    events.value = []
    artifacts.value = null
    frameIndex.value = -1
    return
  }
  closeStream()
  pauseReplay()
  errorMessage.value = ''
  selectedRunId.value = runId
  events.value = []
  artifacts.value = null
  frameIndex.value = -1
  try {
    const [replay, runArtifacts] = await Promise.all([
      getReplay(runId),
      getArtifacts(runId),
    ])
    backendAvailable.value = true
    events.value = replay
    artifacts.value = runArtifacts
    frameIndex.value = Math.max(events.value.length - 1, 0)
    if (liveMode) {
      const after = events.value.at(-1)?.sequence || 0
      stream = openEventStream(
        runId,
        after,
        (event) => {
          const wasLatest = frameIndex.value >= events.value.length - 1
          events.value = appendUniqueEvent(events.value, event)
          if (wasLatest && !isPlaying.value) {
            frameIndex.value = events.value.length - 1
          }
          liveConnected.value = true
        },
        () => {
          liveConnected.value = false
        },
      )
      liveConnected.value = true
    }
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

// Space toggles replay only when the page itself is being read.
// Let focused buttons, inputs, selects, editable content and dialogs use Space normally.
const onReplaySpace = (event) => {
  if (event.code !== 'Space' && event.key !== ' ') return
  if (event.repeat || event.isComposing || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return
  if (!events.value.length || authOpen.value || workflowOpen.value) return
  const target = event.target
  if (target instanceof Element && target.closest(
    'button, a[href], input, select, textarea, summary, [contenteditable], '
    + '[role="button"], [role="textbox"], [role="combobox"], [role="slider"], '
    + '[role="dialog"], [aria-modal="true"], [data-disable-replay-hotkeys]',
  )) return
  event.preventDefault()
  toggleReplay()
}

watch(playbackSpeed, () => {
  if (isPlaying.value) {
    pauseReplay()
    toggleReplay()
  }
})

const exportSelectedRun = () => downloadReplayCsv(selectedRunId.value, events.value)

const refreshAuth = async () => {
  try { auth.value = await getAuthStatus() }
  catch { auth.value = { enabled: false, authenticated: false, login: null } }
}
const openAuth = async (target = '') => {
  workflowOpen.value = false
  previousFocus = document.activeElement
  authMessage.value = ''
  authTarget.value = target
  authOpen.value = true
  managedRunId.value = selectedRunId.value
  await refreshAuth()
  await nextTick()
  modalPanel.value?.focus()
  if (target === 'upload' && auth.value.authenticated) {
    uploadSection.value?.scrollIntoView({ block: 'start', behavior: 'smooth' })
  }
}
const openUpload = async () => {
  await openAuth('upload')
}
const closeAuth = () => {
  if (authBusy.value) return
  authOpen.value = false
  authMessage.value = ''
  deleteConfirmation.value = ''
  nextTick(() => previousFocus?.focus?.())
}
const openWorkflow = async () => {
  authOpen.value = false
  previousFocus = document.activeElement
  workflowCopied.value = false
  workflowOpen.value = true
  await nextTick()
  workflowPanel.value?.focus()
}
const closeWorkflow = () => {
  workflowOpen.value = false
  workflowCopied.value = false
  nextTick(() => previousFocus?.focus?.())
}
const copyWorkflowCommand = async () => {
  try {
    await navigator.clipboard.writeText(localSetupCommand)
    workflowCopied.value = true
    setTimeout(() => { workflowCopied.value = false }, 1800)
  } catch {
    workflowCopied.value = false
  }
}
const onModalKeydown = event => trapModalFocus(event, modalPanel.value, closeAuth)
const onWorkflowKeydown = event => trapModalFocus(event, workflowPanel.value, closeWorkflow)
watch([authOpen, workflowOpen], ([openAuthModal, openWorkflowModal]) => {
  document.body.classList.toggle('access-modal-visible', openAuthModal || openWorkflowModal)
})
const onUploadFiles = async event => {
  const files = [...(event.target.files || [])]
  event.target.value = ''
  if (!files.length) return
  authBusy.value = true
  authMessage.value = ''
  uploadProgress.value = 'Validating replay files…'
  try {
    const result = await publishFiles(files, message => { uploadProgress.value = message })
    uploadProgress.value = result.status === 'unchanged'
      ? `Already published: ${result.runId}` : `Published successfully: ${result.runId}`
    await refreshRuns()
  } catch (error) {
    uploadProgress.value = ''
    authMessage.value = String(error.message || error)
    if (/401|403/.test(authMessage.value)) await refreshAuth()
  } finally { authBusy.value = false }
}
const confirmDeleteRun = async () => {
  const runId = managedRunId.value
  if (!runId || deleteConfirmation.value !== runId || authBusy.value) return
  authBusy.value = true
  authMessage.value = ''
  try {
    const response = await deletePublishedRun(runId)
    if (response.status !== 'deleted') throw new Error('The deletion was not confirmed')
    deleteConfirmation.value = ''
    managedRunId.value = ''
    uploadProgress.value = `Deleted ${runId}`
    await refreshRuns()
  } catch (error) {
    authMessage.value = String(error.message || error)
    if (/401|403/.test(authMessage.value)) await refreshAuth()
  } finally { authBusy.value = false }
}
const signOut = async () => {
  authBusy.value = true
  try { await signOutGithub(); auth.value = { ...auth.value, authenticated: false, login: null } }
  catch (error) { authMessage.value = String(error.message || error) }
  finally { authBusy.value = false }
}


onMounted(async () => {
  document.addEventListener('keydown', onReplaySpace)
  await refreshAuth()
  const params = new URLSearchParams(window.location.search)
  const result = params.get('auth')
  if (result) {
    window.history.replaceState({}, '', window.location.pathname + window.location.hash)
    await openAuth()
    authMessage.value = ({ permission: 'Your GitHub account does not have write access to this repository.',
      denied: 'GitHub did not authorize access.', cancelled: 'Sign-in was cancelled.',
      state: 'Sign-in expired or could not be verified. Please try again.',
      setup: 'The project owner needs to configure GitHub sign-in in Cloudflare.',
      service: 'GitHub sign-in is temporarily unavailable.' })[result] || ''
    if (result === 'success') uploadProgress.value = 'Signed in with GitHub. You can now manage published runs.'
  }
  await refreshRuns()
  if (liveMode) runRefreshTimer = setInterval(refreshRuns, 3000)
})
onBeforeUnmount(() => {
  document.removeEventListener('keydown', onReplaySpace)
  document.body.classList.remove('access-modal-visible')
  closeStream()
  pauseReplay()
  if (runRefreshTimer) clearInterval(runRefreshTimer)
})
</script>
