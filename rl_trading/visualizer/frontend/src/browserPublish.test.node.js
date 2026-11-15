import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { bundleFromFiles, publishFiles } from './browserPublish.js'

const file = (name, content) => ({ name, size: new TextEncoder().encode(content).length,
  text: async () => content, arrayBuffer: async () => new TextEncoder().encode(content).buffer })
const sample = () => Array.from({ length: 3 }, (_, i) => ({
  sequence: i + 1, run_id: 'run1', event_type: 'training_step', timestep: i,
})).map(x => JSON.stringify(x)).join('\n') + '\n'

describe('browser experiment publication', () => {
  it('parses event source, verifies run IDs, and adds optional metadata', async () => {
    const data = await bundleFromFiles([file('events.jsonl', sample()), file('run_manifest.json', '{"run_id":"run1","profile":"laptop"}')])
    assert.equal(data.sourceRunId, 'run1')
    assert.equal(data.eventCount, 3)
    assert.equal(data.sha256.length, 64)
    assert.equal(data.lastEvent.sequence, 3)
    assert.equal(data.runManifest.profile, 'laptop')
  })
  it('rejects malformed events, ambiguous folders and inconsistent metadata', async () => {
    await assert.rejects(bundleFromFiles([]), /exactly one/)
    await assert.rejects(bundleFromFiles([file('events.jsonl', sample()),file('events.jsonl', sample())]), /exactly one/)
    await assert.rejects(bundleFromFiles([file('events.jsonl', '{"sequence":1,"run_id":"run1"}\n{"sequence":1,"run_id":"run1"}')]), /unordered/)
    await assert.rejects(bundleFromFiles([file('events.jsonl', sample()),file('replay_manifest.json', '{"sha256":"0"}')]), /checksum/)
    await assert.rejects(bundleFromFiles([file('events.jsonl', sample()),file('run_manifest.json', '{"run_id":"different"}')]), /different/)
  })
  it('publishes in three explicit phases using same-origin actions only', async () => {
    const original = globalThis.fetch
    const requests = []
    try {
      globalThis.fetch = async (url, options) => {
        requests.push([url, options])
        if (url.endsWith('/start')) return Response.json({ status: 'uploading', runId: 'user__run1', uploadToken: 'abc123' })
        if (url.endsWith('/chunk')) return Response.json({ status: 'stored' })
        if (url.endsWith('/finish')) return Response.json({ status: 'published', runId: 'user__run1' })
        throw new Error('Unexpected request')
      }
      const done = await publishFiles([file('events.jsonl', sample())])
      assert.equal(done.status, 'published')
      assert.deepEqual(requests.map(x => x[0]), ['/api/publish/start', '/api/publish/chunk', '/api/publish/finish'])
      for (const [, options] of requests) {
        assert.equal(options.credentials, 'same-origin')
        assert.equal(options.headers['X-CSCEDRL-Action'], '1')
      }
    } finally { globalThis.fetch = original }
  })
})
