export const sortEvents = (events) =>
  [...events].sort((left, right) => Number(left.sequence) - Number(right.sequence))

export const appendUniqueEvent = (events, incoming) => {
  if (!incoming || incoming.sequence == null) return events
  if (events.some((event) => Number(event.sequence) === Number(incoming.sequence))) {
    return events
  }
  return sortEvents([...events, incoming])
}

export const visibleEventsAt = (events, index) => {
  if (!events.length || index < 0) return []
  return events.slice(0, Math.min(index + 1, events.length))
}

export const latestValue = (events, key) => {
  for (let index = events.length - 1; index >= 0; index -= 1) {
    const value = events[index]?.[key]
    if (value !== null && value !== undefined && Number.isFinite(Number(value))) {
      return Number(value)
    }
  }
  return null
}

const finiteValues = (events, key) =>
  events.map((event) => Number(event?.[key])).filter(Number.isFinite)

const firstOrNull = (values) => (values.length ? values[0] : null)
const lastOrNull = (values) => (values.length ? values.at(-1) : null)
const change = (first, latest, lowerIsBetter = false) => {
  if (!Number.isFinite(first) || !Number.isFinite(latest)) return null
  return lowerIsBetter ? first - latest : latest - first
}

export const learningSummary = (events) => {
  const steps = events.filter((event) => event.event_type === 'training_step')
  const validations = events.filter((event) => event.event_type === 'validation_evaluation')
  const eligibleValidations = validations.filter((event) => event.eligible_for_stopping === true)
  const rewards = finiteValues(steps, 'latest_reward')
  const rollingRewards = finiteValues(steps, 'mean_reward_100')
  const sharpes = finiteValues(validations, 'sharpe_ratio')
  const eligibleSharpes = finiteValues(eligibleValidations, 'sharpe_ratio')
  const returns = finiteValues(validations, 'total_return')
  const drawdowns = finiteValues(validations, 'maximum_drawdown')

  const firstSharpe = firstOrNull(sharpes)
  const latestSharpe = lastOrNull(sharpes)
  const bestSharpe = sharpes.length ? Math.max(...sharpes) : null
  const bestEligibleSharpe = eligibleSharpes.length ? Math.max(...eligibleSharpes) : null
  const firstReturn = firstOrNull(returns)
  const latestReturn = lastOrNull(returns)
  const firstDrawdown = firstOrNull(drawdowns)
  const latestDrawdown = lastOrNull(drawdowns)
  const bestDrawdown = drawdowns.length ? Math.min(...drawdowns) : null
  const firstMeanReward = firstOrNull(rollingRewards)
  const latestMeanReward = lastOrNull(rollingRewards)

  return {
    negativeRewards: rewards.filter((value) => value < 0).length,
    samples: steps.length,
    validationCount: validations.length,
    eligibleValidationCount: eligibleValidations.length,
    firstSharpe,
    latestSharpe,
    bestSharpe,
    bestEligibleSharpe,
    sharpeChange: change(firstSharpe, latestSharpe),
    sharpeImprovement:
      Number.isFinite(firstSharpe) && Number.isFinite(bestSharpe)
        ? bestSharpe - firstSharpe
        : null,
    firstReturn,
    latestReturn,
    returnChange: change(firstReturn, latestReturn),
    firstDrawdown,
    latestDrawdown,
    bestDrawdown,
    drawdownChange: change(firstDrawdown, latestDrawdown, true),
    firstMeanReward,
    latestMeanReward,
    rewardChange: change(firstMeanReward, latestMeanReward),
  }
}

export const seriesByContext = (events, key, eventTypes = null) => {
  const grouped = new Map()
  for (const event of events) {
    if (eventTypes && !eventTypes.includes(event.event_type)) continue
    const value = Number(event[key])
    const timestep = Number(event.timestep)
    if (!Number.isFinite(value) || !Number.isFinite(timestep)) continue
    const label = `${String(event.algorithm || 'system').toUpperCase()} seed ${event.seed ?? '-'}`
    if (!grouped.has(label)) grouped.set(label, [])
    grouped.get(label).push({ x: timestep, y: value })
  }
  return [...grouped.entries()].map(([label, data]) => ({ label, data, metricKey: key }))
}

export const changeSeriesByContext = (
  events,
  key,
  eventTypes = null,
  { lowerIsBetter = false } = {},
) =>
  seriesByContext(events, key, eventTypes).map((series) => {
    const first = series.data[0]?.y
    return {
      ...series,
      metricKey: `${key}_change`,
      data: series.data.map((point) => ({
        x: point.x,
        y: lowerIsBetter ? first - point.y : point.y - first,
      })),
    }
  })

const METRIC_RULES = {
  latest_reward: { label: 'Latest reward', direction: 'higher', minPoints: 8 },
  mean_reward_100: { label: '100-step mean reward', direction: 'higher', minPoints: 8 },
  portfolio_value: { label: 'Portfolio value', direction: 'higher', minPoints: 8 },
  cash: { label: 'Cash balance', direction: 'context', minPoints: 8 },
  turnover: { label: 'Turnover', direction: 'lower', minPoints: 8 },
  transaction_cost: { label: 'Transaction cost', direction: 'lower', minPoints: 8 },
  drawdown: { label: 'Training drawdown', direction: 'lower', minPoints: 8 },
  target_cash_weight: { label: 'Target cash weight', direction: 'context', minPoints: 8 },
  benchmark_return: { label: 'Benchmark return', direction: 'context', minPoints: 8 },
  action_mean: { label: 'Action mean', direction: 'context', minPoints: 8 },
  action_std: { label: 'Action dispersion', direction: 'context', minPoints: 8 },
  action_min: { label: 'Action minimum', direction: 'context', minPoints: 8 },
  action_max: { label: 'Action maximum', direction: 'context', minPoints: 8 },
  train_learning_rate: { label: 'Learning rate', direction: 'context', minPoints: 8 },
  train_entropy_loss: { label: 'Entropy loss', direction: 'context', minPoints: 8 },
  train_policy_gradient_loss: { label: 'Policy-gradient loss', direction: 'context', minPoints: 8 },
  train_value_loss: { label: 'Value loss', direction: 'lower', minPoints: 8 },
  train_actor_loss: { label: 'Actor loss', direction: 'context', minPoints: 8 },
  train_critic_loss: { label: 'Critic loss', direction: 'lower', minPoints: 8 },
  train_loss: { label: 'Combined optimizer loss', direction: 'context', minPoints: 8 },
  train_approx_kl: { label: 'Approximate KL', direction: 'context', minPoints: 8 },
  train_clip_fraction: { label: 'Clip fraction', direction: 'context', minPoints: 8 },
  train_explained_variance: { label: 'Explained variance', direction: 'higher', minPoints: 8 },
  train_std: { label: 'Policy standard deviation', direction: 'context', minPoints: 8 },
  train_n_updates: { label: 'Optimizer updates', direction: 'context', minPoints: 8 },
  train_clip_range: { label: 'PPO clip range', direction: 'context', minPoints: 8 },
  sharpe_ratio: { label: 'Validation Sharpe', direction: 'higher', minPoints: 3 },
  total_return: { label: 'Validation return', direction: 'higher', minPoints: 3 },
  maximum_drawdown: { label: 'Validation drawdown', direction: 'lower', minPoints: 3 },
  no_improve_evals: { label: 'Validation checks without a new best', direction: 'lower', minPoints: 3 },
}

const CHANGE_RULE = { label: 'Improvement', direction: 'higher', minPoints: 3 }
const STRUCTURAL_NUMERIC_KEYS = new Set(['schema_version', 'sequence', 'seed', 'timestep'])

export const metricRule = (key) => {
  if (String(key).endsWith('_change')) return { ...CHANGE_RULE }
  return {
    label: String(key).replaceAll('_', ' '),
    direction: 'context',
    minPoints: 8,
    ...(METRIC_RULES[key] || {}),
  }
}

const average = (values) => values.reduce((sum, value) => sum + value, 0) / values.length

const standardDeviation = (values) => {
  if (values.length < 2) return 0
  const mean = average(values)
  const variance = average(values.map((value) => (value - mean) ** 2))
  return Math.sqrt(variance)
}

export const summarizeTrend = (
  values,
  { direction = 'higher', minPoints = 8, maxPoints = 40 } = {},
) => {
  const finite = values.map(Number).filter(Number.isFinite)
  if (!finite.length) {
    return { status: 'waiting', label: 'Waiting for data', points: 0, delta: null }
  }

  const recent = finite.slice(-Math.max(minPoints, Math.min(maxPoints, finite.length)))
  if (recent.length < minPoints) {
    return {
      status: 'waiting',
      label: `Waiting for ${minPoints - recent.length} more point${minPoints - recent.length === 1 ? '' : 's'}`,
      points: recent.length,
      delta: null,
      latest: recent.at(-1),
    }
  }

  const bucketSize = Math.max(1, Math.floor(recent.length / 3))
  const firstMean = average(recent.slice(0, bucketSize))
  const lastMean = average(recent.slice(-bucketSize))
  const delta = lastMean - firstMean
  const noise = standardDeviation(recent)
  const tolerance = Math.max(Math.abs(firstMean) * 0.005, noise * 0.05, 1e-10)

  if (direction === 'context') {
    const movement = Math.abs(delta) <= tolerance ? 'Flat' : delta > 0 ? 'Rising' : 'Falling'
    return {
      status: 'context',
      label: `${movement} · no fixed better direction`,
      points: recent.length,
      delta,
      firstMean,
      lastMean,
      latest: recent.at(-1),
    }
  }

  if (Math.abs(delta) <= tolerance) {
    return {
      status: 'stable',
      label: 'Stable / no clear change',
      points: recent.length,
      delta,
      firstMean,
      lastMean,
      latest: recent.at(-1),
    }
  }

  const qualityDelta = direction === 'lower' ? -delta : delta
  return {
    status: qualityDelta > 0 ? 'improving' : 'worsening',
    label: qualityDelta > 0 ? 'Improving' : 'Worsening',
    points: recent.length,
    delta,
    qualityDelta,
    firstMean,
    lastMean,
    latest: recent.at(-1),
  }
}

export const trendForSeries = (series, override = {}) => {
  const rule = { ...metricRule(series?.metricKey), ...override }
  const trend = summarizeTrend(
    (series?.data || []).map((point) => point.y),
    rule,
  )
  return {
    ...trend,
    seriesLabel: series?.label || rule.label,
    metricKey: series?.metricKey,
    metricLabel: rule.label,
    direction: rule.direction,
  }
}

export const trendsForSeries = (seriesList, override = {}) =>
  (seriesList || []).map((series) => trendForSeries(series, override))

const numericMetricKeys = (events) => {
  const keys = new Set()
  for (const event of events) {
    for (const [key, value] of Object.entries(event || {})) {
      if (STRUCTURAL_NUMERIC_KEYS.has(key) || typeof value === 'boolean') continue
      if (value === null || value === undefined || Array.isArray(value) || typeof value === 'object') continue
      if (Number.isFinite(Number(value))) keys.add(key)
    }
  }
  return [...keys]
}

const metricRowsForGroup = (events, eventTypes, groupLabel) => {
  const selected = events.filter((event) => eventTypes.includes(event.event_type))
  return numericMetricKeys(selected).map((key) => {
    const baseRule = metricRule(key)
    const rule = {
      ...baseRule,
      minPoints: groupLabel === 'Validation' ? Math.min(baseRule.minPoints, 3) : baseRule.minPoints,
    }
    const values = finiteValues(selected, key)
    const trend = summarizeTrend(values, rule)
    return {
      ...trend,
      group: groupLabel,
      key,
      metricLabel: rule.label,
      direction: rule.direction,
      current: lastOrNull(values),
    }
  })
}

const priority = [
  'sharpe_ratio',
  'total_return',
  'maximum_drawdown',
  'mean_reward_100',
  'latest_reward',
  'portfolio_value',
  'drawdown',
  'turnover',
  'transaction_cost',
  'train_explained_variance',
  'train_value_loss',
  'train_critic_loss',
  'train_approx_kl',
  'train_clip_fraction',
]

export const metricTrendRows = (events) => {
  const rows = [
    ...metricRowsForGroup(events, ['validation_evaluation'], 'Validation'),
    ...metricRowsForGroup(events, ['training_step', 'training_finished'], 'Training'),
  ]
  return rows.sort((left, right) => {
    const leftRank = priority.indexOf(left.key)
    const rightRank = priority.indexOf(right.key)
    if (leftRank !== rightRank) {
      if (leftRank < 0) return 1
      if (rightRank < 0) return -1
      return leftRank - rightRank
    }
    return `${left.group}:${left.label}`.localeCompare(`${right.group}:${right.label}`)
  })
}
