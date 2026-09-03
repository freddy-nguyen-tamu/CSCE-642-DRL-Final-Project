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
  const rewards = finiteValues(steps, 'latest_reward')
  const rollingRewards = finiteValues(steps, 'mean_reward_100')
  const sharpes = finiteValues(validations, 'sharpe_ratio')
  const returns = finiteValues(validations, 'total_return')
  const drawdowns = finiteValues(validations, 'maximum_drawdown')

  const firstSharpe = firstOrNull(sharpes)
  const latestSharpe = lastOrNull(sharpes)
  const bestSharpe = sharpes.length ? Math.max(...sharpes) : null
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
    firstSharpe,
    latestSharpe,
    bestSharpe,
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
  return [...grouped.entries()].map(([label, data]) => ({ label, data }))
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
      label: series.label,
      data: series.data.map((point) => ({
        x: point.x,
        y: lowerIsBetter ? first - point.y : point.y - first,
      })),
    }
  })
