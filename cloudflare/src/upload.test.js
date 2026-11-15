import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { githubWriter, handleDelete, handleUpload } from './upload.js'
import { handleReplayApi } from './routes.js'

class Collection {
  constructor() { this.items = new Map() }
  async createIndex() { return 'runId_1_chunkIndex_1' }
  async findOne(filter) {
    const doc = this.items.get(filter._id)
    if (!doc) return null
    return Object.entries(filter).every(([key, value]) => doc[key] === value) ? structuredClone(doc) : null
  }
  async updateOne(filter, operations, options = {}) {
    let doc = this.items.get(filter._id)
    if (!doc && options.upsert) doc = { _id: filter._id }
    if (!doc || !Object.entries(filter).every(([key, value]) => doc[key] === value)) {
      return { modifiedCount: 0 }
    }
    Object.assign(doc, operations.$set || {})
    for (const key of Object.keys(operations.$unset || {})) delete doc[key]
    this.items.set(filter._id, doc)
    return { modifiedCount: 1 }
  }
  async deleteOne(filter) {
    const doc = this.items.get(filter._id)
    if (!doc || !Object.entries(filter).every(([key, value]) => doc[key] === value)) {
      return { deletedCount: 0 }
    }
    this.items.delete(filter._id)
    return { deletedCount: 1 }
  }
  async deleteMany(filter) {
    let count = 0
    for (const [id, doc] of this.items.entries()) {
      if (Object.entries(filter).every(([key, value]) => doc[key] === value)) {
        this.items.delete(id)
        count += 1
      }
    }
    return { deletedCount: count }
  }
  async replaceOne(filter, replacement) { this.items.set(filter._id, structuredClone(replacement)); return { acknowledged: true } }
  find(filter) {
    let docs = [...this.items.values()].filter(doc =>
      Object.entries(filter).every(([key, value]) =>
        value && typeof value === 'object' && '$gt' in value
          ? doc[key] > value.$gt : doc[key] === value))
    return {
      sort: ({ chunkIndex }) => {
        docs.sort((a, b) => (a.chunkIndex - b.chunkIndex) * chunkIndex)
        return {
          toArray: async () => structuredClone(docs),
          limit: size => ({ toArray: async () => structuredClone(docs.slice(0, size)) }),
        }
      },
    }
  }
}
const db = () => {
  const runs = new Collection()
  const chunks = new Collection()
  return { collection: name => name === 'runs' ? runs : chunks, runs, chunks }
}
const fakeGitHub = (push, login = 'Researcher-A') => async url => {
  if (url.endsWith('/user')) return Response.json({ login })
  assert.equal(url, `https://api.github.com/repos/freddy-nguyen-tamu/CSCE-642-DRL-Final-Project/collaborators/${login}/permission`)
  return Response.json({ permission: push ? 'write' : 'read' })
}
const request = (path, body, { token = '', github = '', method = 'POST' } = {}) => new Request(
  `https://cscedrl.workers.dev${path}`, {
    method, headers: { 'Content-Type': 'application/json', ...(github ? { Authorization: `Bearer ${github}` } : {}), ...(token ? { 'X-Upload-Token': token } : {}) },
    body: JSON.stringify(body),
  },
)
const events = n => Array.from({ length: n }, (_, i) => ({ sequence: i + 1, run_id: 'run1', event_type: 'training_step' }))
const startBody = () => ({ sourceRunId: 'run1', sha256: 'a'.repeat(64), eventCount: 102,
  lastEvent: { sequence: 102, phase: 'development' }, runManifest: { profile: 'laptop' },
  selectionPlan: null, finalSummary: null, verdict: null, replayManifest: null })

describe('GitHub-only publish gateway', () => {
  it('only accepts verified repo writers, never anonymous or read-only GitHub access', async () => {
    const database = db()
    assert.equal(await githubWriter(request('/api/publish/start', startBody()), fakeGitHub(true)), null)
    const denied = await handleUpload(request('/api/publish/start', startBody(), { github: 'token' }), database, fakeGitHub(false))
    assert.equal(denied.status, 403)
    assert.equal(database.runs.items.size, 0)
  })
  it('checks GitHub identity, accepts chunked upload and exposes it only after validation', async () => {
    const database = db()
    const auth = { github: 'oauth-token' }
    const start = await handleUpload(request('/api/publish/start', startBody(), auth), database, fakeGitHub(true))
    assert.equal(start.status, 200)
    const { runId, uploadToken } = await start.json()
    assert.equal(runId, 'researcher-a__run1')
    assert.match(uploadToken, /^[a-f0-9]{64}$/)
    const before = await handleReplayApi(new Request('https://example.workers.dev/api/runs'), database)
    assert.deepEqual(await before.json(), [])
    const wrong = await handleUpload(request('/api/publish/chunk', { runId, chunkIndex: 0, events: events(100) }, { token: 'wrong', method: 'PUT' }), database)
    assert.equal(wrong.status, 403)
    const finishEarly = await handleUpload(request('/api/publish/finish', { runId }, { token: uploadToken }), database)
    assert.equal(finishEarly.status, 409)
    assert.equal((await handleUpload(request('/api/publish/chunk', {
      runId, chunkIndex: 0, events: events(100),
    }, { token: uploadToken, method: 'PUT' }), database)).status, 200)
    assert.equal((await handleUpload(request('/api/publish/chunk', {
      runId, chunkIndex: 1, events: events(102).slice(100),
    }, { token: uploadToken, method: 'PUT' }), database)).status, 200)
    const finish = await handleUpload(request('/api/publish/finish', { runId }, { token: uploadToken }), database)
    assert.equal(finish.status, 200)
    assert.equal((await finish.json()).eventCount, 102)
    assert.equal(database.runs.items.get(runId).publishState, 'ready')
    assert.equal(database.runs.items.get(runId).uploadTokenHash, undefined)
    const replay = await handleReplayApi(new Request(`https://example.workers.dev/api/runs/${runId}/events?limit=100`), database)
    assert.equal((await replay.json()).length, 100)
    const repeated = await handleUpload(request('/api/publish/start', startBody(), auth), database, fakeGitHub(true))
    assert.equal((await repeated.json()).status, 'unchanged')
    const changed = await handleUpload(request('/api/publish/start', { ...startBody(), sha256: 'b'.repeat(64) }, auth), database, fakeGitHub(true))
    assert.equal(changed.status, 409)
  })
  it('rejects invalid metadata, truncated chunks, and changing chunks on retry', async () => {
    const database = db()
    const start = await handleUpload(request('/api/publish/start', startBody(), { github: 'token' }), database, fakeGitHub(true))
    const { runId, uploadToken } = await start.json()
    const missing = await handleUpload(request('/api/publish/chunk', { runId, chunkIndex: 0, events: events(3) }, { token: uploadToken, method: 'PUT' }), database)
    assert.equal(missing.status, 400)
    const original = events(100)
    assert.equal((await handleUpload(request('/api/publish/chunk', { runId, chunkIndex: 0, events: original }, { token: uploadToken, method: 'PUT' }), database)).status, 200)
    const modified = structuredClone(original)
    modified[0].event_type = 'altered'
    assert.equal((await handleUpload(request('/api/publish/chunk', { runId, chunkIndex: 0, events: modified }, { token: uploadToken, method: 'PUT' }), database)).status, 409)
    const unexpected = await handleUpload(request('/api/publish/start', { ...startBody(), sourceRunId: '../unsafe' }, { github: 'token' }), database, fakeGitHub(true))
    assert.equal(unexpected.status, 400)
  })
})


describe('GitHub-authorized permanent run deletion', () => {
  const prepare = async () => {
    const database = db()
    const start = await handleUpload(request('/api/publish/start', startBody(), { github: 'token' }), database, fakeGitHub(true))
    const { runId, uploadToken } = await start.json()
    for (const [chunkIndex, batch] of [[0, events(100)], [1, events(102).slice(100)]]) {
      const result = await handleUpload(request('/api/publish/chunk', { runId, chunkIndex, events: batch }, { token: uploadToken, method: 'PUT' }), database)
      assert.equal(result.status, 200)
    }
    const done = await handleUpload(request('/api/publish/finish', { runId }, { token: uploadToken }), database)
    assert.equal(done.status, 200)
    return { database, runId }
  }
  const deleteRequest = (id, github = 'token') => request(`/api/publish/runs/${id}`, undefined, { github, method: 'DELETE' })

  it("allows any verified repository writer to delete another collaborator's published run", async () => {
    const { database, runId } = await prepare()
    const verified = await githubWriter(deleteRequest(runId), fakeGitHub(true, 'researcher-b'))
    assert.equal(verified, 'researcher-b')
    const result = await handleDelete(deleteRequest(runId), database, verified)
    assert.equal(result.status, 200)
    assert.deepEqual(await result.json(), { status: 'deleted', runId, deletedBy: 'researcher-b', deletedChunks: 2 })
    assert.equal(database.runs.items.size, 0)
    assert.equal(database.chunks.items.size, 0)
    const view = await handleReplayApi(new Request('https://example.workers.dev/api/runs'), database)
    assert.deepEqual(await view.json(), [])
    const repeat = await handleDelete(deleteRequest(runId), database, verified)
    assert.equal(repeat.status, 404)
  })

  it('rejects guests, read-only collaborators, unsafe IDs and non-DELETE requests', async () => {
    const { database, runId } = await prepare()
    const guest = await githubWriter(deleteRequest(runId, ''), fakeGitHub(true))
    const viewer = await githubWriter(deleteRequest(runId), fakeGitHub(false))
    assert.equal(guest, null)
    assert.equal(viewer, null)
    assert.equal((await handleDelete(deleteRequest(runId), database, guest)).status, 403)
    assert.equal((await handleDelete(deleteRequest(runId), database, viewer)).status, 403)
    assert.equal((await handleDelete(deleteRequest('..%2Fsecret'), database, 'researcher-b')).status, 400)
    assert.equal((await handleDelete(request(`/api/publish/runs/${runId}`, undefined, { github:'token' }), database, 'researcher-b')).status, 405)
    assert.equal(database.runs.items.size, 1)
    assert.equal(database.chunks.items.size, 2)
  })

  it('cannot delete a partially uploaded run', async () => {
    const database = db()
    const res = await handleUpload(request('/api/publish/start', startBody(), {github:'token'}), database, fakeGitHub(true))
    const { runId } = await res.json()
    assert.equal((await handleDelete(deleteRequest(runId), database, 'researcher-b')).status, 409)
    assert.equal(database.runs.items.get(runId).publishState, 'uploading')
  })
})
