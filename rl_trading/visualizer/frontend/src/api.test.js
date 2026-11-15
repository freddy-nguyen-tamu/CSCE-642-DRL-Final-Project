import { describe, expect, it, vi } from 'vitest'
import { getReplay, listRuns } from './api.js'

describe('Cloudflare and local replay transport', () => {
  it('fetches public runs without supplying credentials or keys', async () => {
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async () => new Response('[]', { status: 200 }))
      await listRuns()
      expect(globalThis.fetch.mock.calls[0][0]).toBe('/api/runs')
      expect(globalThis.fetch.mock.calls[0][1]).toBeUndefined()
    } finally { globalThis.fetch = old }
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
  it('surfaces a database outage instead of asking for a retired key', async () => {
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async () => new Response('{"error":"Storage unavailable"}', { status: 503 }))
      await expect(listRuns()).rejects.toMatchObject({ status: 503 })
    } finally { globalThis.fetch = old }
  })
})

describe('collaborator management API', () => {
  it('checks session and sends delete requests with explicit CSRF header', async () => {
    const { getAuthStatus, deletePublishedRun } = await import('./api.js')
    const old = globalThis.fetch
    try {
      globalThis.fetch = vi.fn(async url => new Response(JSON.stringify(
        url === '/api/auth/me' ? { enabled: true, authenticated: true, login: 'researcher-b' } : { status: 'deleted' }
      ), { status: 200 }))
      expect((await getAuthStatus()).login).toBe('researcher-b')
      await deletePublishedRun('researcher-b__run1')
      expect(globalThis.fetch.mock.calls[1][0]).toBe('/api/publish/runs/researcher-b__run1')
      expect(globalThis.fetch.mock.calls[1][1]).toMatchObject({
        method: 'DELETE', credentials: 'same-origin', headers: { 'X-CSCEDRL-Action': '1' },
      })
    } finally { globalThis.fetch = old }
  })
})
