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

export const learningSummary = (events) => {
  const steps = events.filter((event) => event.event_type === 'training_step')
  const validations = events.filter((event) => event.event_type === 'validation_evaluation')
  const rewards = steps
    .map((event) => Number(event.latest_reward))
    .filter(Number.isFinite)
  const negativeRewards = rewards.filter((value) => value < 0).length
  const firstSharpe = validations
    .map((event) => Number(event.sharpe_ratio))
    .find(Number.isFinite)
  const finiteSharpes = validations
    .map((event) => Number(event.sharpe_ratio))
    .filter(Number.isFinite)
  const bestSharpe = finiteSharpes.length ? Math.max(...finiteSharpes) : null
  return {
    negativeRewards,
    samples: steps.length,
    firstSharpe: Number.isFinite(firstSharpe) ? firstSharpe : null,
    bestSharpe,
    sharpeImprovement:
      Number.isFinite(firstSharpe) && Number.isFinite(bestSharpe)
        ? bestSharpe - firstSharpe
        : null,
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
