import { describe, expect, it, vi } from 'vitest'
import { getReplay, listRuns, setReplayAccessKey } from './api.js'

describe('Cloudflare and local replay transport', () => {
  it('uses private header without putting the viewer secret in a URL', async () => {
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async () => new Response('[]', { status: 200 }))
      setReplayAccessKey('private-access')
      await listRuns()
      expect(globalThis.fetch.mock.calls[0][0]).toBe('/api/runs')
      expect(globalThis.fetch.mock.calls[0][1].headers['X-Replay-Key']).toBe('private-access')
    } finally { globalThis.fetch = old; setReplayAccessKey('') }
  })
  it('paginates ordered frames rather than requiring an enormous server response', async () => {
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async (url) => {
        const after = Number(new URL(url, 'https://test.invalid').searchParams.get('afterSequence'))
        const events = Array.from({ length: after ? 1 : 500 }, (_, i) => ({ sequence: after + i + 1 }))
        return new Response(JSON.stringify(events), { status: 200 })
      })
      const events = await getReplay('run1')
      expect(events).toHaveLength(501)
      expect(events.at(-1).sequence).toBe(501)
      expect(globalThis.fetch).toHaveBeenCalledTimes(2)
    } finally { globalThis.fetch = old }
  })
  it('surfaces missing access as an explicit 401', async () => {
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async () => new Response('{"error":"Access key required"}', { status: 401 }))
      await expect(listRuns()).rejects.toMatchObject({ status: 401 })
    } finally { globalThis.fetch = old }
  })
})
