import { describe, expect, it } from 'vitest'
import {
  appendUniqueEvent,
  changeSeriesByContext,
  learningSummary,
  metricTrendRows,
  summarizeTrend,
  trendsForSeries,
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
        eligible_for_stopping: true,
      },
      {
        event_type: 'validation_evaluation',
        sharpe_ratio: 0.8,
        total_return: 0.16,
        maximum_drawdown: 0.12,
        eligible_for_stopping: true,
      },
    ])
    expect(summary.negativeRewards).toBe(1)
    expect(summary.validationCount).toBe(2)
    expect(summary.bestSharpe).toBe(0.8)
    expect(summary.bestEligibleSharpe).toBe(0.8)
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
    expect(series[0].data).toHaveLength(2)
    expect(series[0].data[0].y).toBeCloseTo(0)
    expect(series[0].data[1].y).toBeCloseTo(0.5)
    expect(series[1].data).toHaveLength(2)
    expect(series[1].data[0].y).toBeCloseTo(0)
    expect(series[1].data[1].y).toBeCloseTo(-0.1)
  })

  it('labels improving and worsening trends once enough data exists', () => {
    expect(summarizeTrend([1, 2, 3, 4, 5, 6, 7, 8], { direction: 'higher', minPoints: 8 }).status).toBe('improving')
    expect(summarizeTrend([0.10, 0.11, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25], { direction: 'lower', minPoints: 8 }).status).toBe('worsening')
    expect(summarizeTrend([1, 2, 3], { direction: 'higher', minPoints: 8 }).status).toBe('waiting')
  })

  it('keeps context-only variables visible without pretending one direction is better', () => {
    const trend = summarizeTrend([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], {
      direction: 'context',
      minPoints: 8,
    })
    expect(trend.status).toBe('context')
    expect(trend.label).toContain('no fixed better direction')
  })

  it('builds variable-by-variable training and validation trend rows', () => {
    const events = []
    for (let index = 0; index < 8; index += 1) {
      events.push({
        event_type: 'training_step',
        latest_reward: -0.08 + index * 0.01,
        drawdown: 0.30 - index * 0.02,
        action_std: 0.5 + index * 0.01,
      })
    }
    for (let index = 0; index < 3; index += 1) {
      events.push({
        event_type: 'validation_evaluation',
        sharpe_ratio: 0.1 + index * 0.2,
        maximum_drawdown: 0.25 - index * 0.03,
      })
    }
    const rows = metricTrendRows(events)
    expect(rows.find((row) => row.group === 'Training' && row.key === 'latest_reward').status).toBe('improving')
    expect(rows.find((row) => row.group === 'Training' && row.key === 'drawdown').status).toBe('improving')
    expect(rows.find((row) => row.group === 'Training' && row.key === 'action_std').status).toBe('context')
    expect(rows.find((row) => row.group === 'Validation' && row.key === 'sharpe_ratio').status).toBe('improving')
  })

  it('adds a trend judgment to every chart series', () => {
    const trends = trendsForSeries([
      {
        label: 'PPO seed 7',
        metricKey: 'mean_reward_100',
        data: Array.from({ length: 8 }, (_, index) => ({ x: index, y: -0.08 + index * 0.01 })),
      },
    ])
    expect(trends).toHaveLength(1)
    expect(trends[0].status).toBe('improving')
  })

  it('does not present pre-eligibility Sharpe as the model-selection best', () => {
    const summary = learningSummary([
      { event_type: 'validation_evaluation', sharpe_ratio: 1.4, eligible_for_stopping: false },
      { event_type: 'validation_evaluation', sharpe_ratio: 0.3, eligible_for_stopping: true },
      { event_type: 'validation_evaluation', sharpe_ratio: 0.5, eligible_for_stopping: true },
    ])
    expect(summary.bestSharpe).toBe(1.4)
    expect(summary.bestEligibleSharpe).toBe(0.5)
    expect(summary.eligibleValidationCount).toBe(2)
  })

})
