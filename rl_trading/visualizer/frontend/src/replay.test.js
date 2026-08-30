import { describe, expect, it } from 'vitest'
import {
  appendUniqueEvent,
  learningSummary,
  visibleEventsAt,
} from './replay'

describe('replay helpers', () => {
  it('deduplicates and preserves sequence order', () => {
    let events = []
    events = appendUniqueEvent(events, { sequence: 2 })
    events = appendUniqueEvent(events, { sequence: 1 })
    events = appendUniqueEvent(events, { sequence: 2 })
    expect(events.map((event) => event.sequence)).toEqual([1, 2])
  })

  it('replays only through the selected frame', () => {
    const events = [{ sequence: 1 }, { sequence: 2 }, { sequence: 3 }]
    expect(visibleEventsAt(events, 1)).toHaveLength(2)
  })

  it('summarizes mistakes and validation improvement', () => {
    const summary = learningSummary([
      { event_type: 'training_step', latest_reward: -0.2 },
      { event_type: 'training_step', latest_reward: 0.4 },
      { event_type: 'validation_evaluation', sharpe_ratio: 0.2 },
      { event_type: 'validation_evaluation', sharpe_ratio: 0.8 },
    ])
    expect(summary.negativeRewards).toBe(1)
    expect(summary.bestSharpe).toBe(0.8)
    expect(summary.sharpeImprovement).toBeCloseTo(0.6)
  })
})
