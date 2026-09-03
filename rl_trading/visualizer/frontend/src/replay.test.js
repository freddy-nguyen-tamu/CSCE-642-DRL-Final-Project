import { describe, expect, it } from 'vitest'
import {
  appendUniqueEvent,
  changeSeriesByContext,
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

  it('summarizes improvement from first to latest validation', () => {
    const summary = learningSummary([
      { event_type: 'training_step', latest_reward: -0.2, mean_reward_100: -0.1 },
      { event_type: 'training_step', latest_reward: 0.4, mean_reward_100: 0.05 },
      {
        event_type: 'validation_evaluation',
        sharpe_ratio: 0.2,
        total_return: 0.1,
        maximum_drawdown: 0.2,
      },
      {
        event_type: 'validation_evaluation',
        sharpe_ratio: 0.8,
        total_return: 0.16,
        maximum_drawdown: 0.12,
      },
    ])
    expect(summary.negativeRewards).toBe(1)
    expect(summary.validationCount).toBe(2)
    expect(summary.bestSharpe).toBe(0.8)
    expect(summary.latestSharpe).toBe(0.8)
    expect(summary.sharpeChange).toBeCloseTo(0.6)
    expect(summary.returnChange).toBeCloseTo(0.06)
    expect(summary.drawdownChange).toBeCloseTo(0.08)
    expect(summary.rewardChange).toBeCloseTo(0.15)
  })

  it('builds change-from-first chart series without mixing seeds', () => {
    const series = changeSeriesByContext(
      [
        { event_type: 'validation_evaluation', algorithm: 'ppo', seed: 7, timestep: 5, sharpe_ratio: 0.2 },
        { event_type: 'validation_evaluation', algorithm: 'ppo', seed: 42, timestep: 5, sharpe_ratio: 0.5 },
        { event_type: 'validation_evaluation', algorithm: 'ppo', seed: 7, timestep: 10, sharpe_ratio: 0.7 },
        { event_type: 'validation_evaluation', algorithm: 'ppo', seed: 42, timestep: 10, sharpe_ratio: 0.4 },
      ],
      'sharpe_ratio',
      ['validation_evaluation'],
    )
    expect(series).toHaveLength(2)
    expect(series[0].data.map((point) => point.y)).toEqual([0, 0.5])
    expect(series[1].data.map((point) => point.y)).toEqual([0, -0.1])
  })
})
