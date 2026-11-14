import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { handleReplayApi, isValidRunId, validReadKey } from './routes.js'

const makeDb = () => {
  const run = {
    _id: 'researcher-a__run-1', runId: 'researcher-a__run-1',
    owner: 'researcher-a', profile: 'laptop', status: 'interrupted',
    publishState: 'ready', runManifest: { profile: 'laptop' },
  }
  const chunks = [
    { chunkIndex: 0, runId: run.runId, lastSequence: 2, events: [{ sequence: 1 }, { sequence: 2 }] },
    { chunkIndex: 1, runId: run.runId, lastSequence: 4, events: [{ sequence: 3 }, { sequence: 4 }] },
  ]
  const query = (items) => ({
    sort: () => ({ limit: (size) => ({ toArray: async () => items.slice(0, size) }) }),
  })
  return {
    collection: (name) => name === 'runs'
      ? {
        find: () => query([run]),
        findOne: async (where) => where._id === run.runId ? run : null,
      }
      : {
        find: (where) => query(chunks.filter((item) =>
          item.runId === where.runId && item.lastSequence > where.lastSequence.$gt)),
      },
  }
}

describe('read-only replay API', () => {
  it('never accepts unsafe run IDs', () => {
    assert.equal(isValidRunId('a__b'), true)
    assert.equal(isValidRunId('../admin'), false)
    assert.equal(isValidRunId('$where'), false)
    assert.equal(isValidRunId(''), false)
  })
  it('returns runs and evidence in the established frontend shape', async () => {
    const db = makeDb()
    const runs = await handleReplayApi(new Request('https://example.workers.dev/api/runs'), db)
    assert.equal(runs.status, 200)
    assert.equal((await runs.json())[0].runId, 'researcher-a__run-1')
    const artifacts = await handleReplayApi(new Request('https://example.workers.dev/api/runs/researcher-a__run-1/artifacts'), db)
    assert.equal((await artifacts.json()).runManifest.profile, 'laptop')
  })
  it('supports forward-only pagination without changing sequence order', async () => {
    const db = makeDb()
    const next = await handleReplayApi(new Request('https://example.workers.dev/api/runs/researcher-a__run-1/events?afterSequence=2&limit=2'), db)
    assert.deepEqual((await next.json()).map(e => e.sequence), [3, 4])
    const replay = await handleReplayApi(new Request('https://example.workers.dev/api/runs/researcher-a__run-1/replay'), db)
    assert.deepEqual((await replay.json()).map(e => e.sequence), [1, 2, 3, 4])
  })
  it('rejects writes, unknown runs, invalid pagination, and unsafe paths', async () => {
    const db = makeDb()
    const status = async (url, init) => (await handleReplayApi(new Request(url, init), db)).status
    assert.equal(await status('https://example.workers.dev/api/runs', { method: 'POST' }), 405)
    assert.equal(await status('https://example.workers.dev/api/runs/missing/events'), 404)
    assert.equal(await status('https://example.workers.dev/api/runs/researcher-a__run-1/events?limit=999'), 400)
    assert.equal(await status('https://example.workers.dev/api/runs/%24where/events'), 400)
  })
  it('requires the correct shared viewer access key', async () => {
    assert.equal(await validReadKey('secret-123', 'secret-123'), true)
    assert.equal(await validReadKey('secret-124', 'secret-123'), false)
    assert.equal(await validReadKey('', ''), false)
  })
})
