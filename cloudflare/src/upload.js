// GitHub-authorized replay publication. The writer MongoDB URI never leaves the Worker.
// A repository collaborator must have GitHub *push* access; merely knowing a
// repository URL or the shared replay viewing key is insufficient.
const SAFE_RUN = /^[A-Za-z0-9._-]{1,100}$/
const SAFE_LOGIN = /^[A-Za-z0-9-]{1,39}$/
const MAX_CHUNK_EVENTS = 100
const MAX_REQUEST_BYTES = 1024 * 1024
const GITHUB_REPO = 'freddy-nguyen-tamu/CSCE-642-DRL-Final-Project'

const answer = (value, status = 200) => Response.json(value, {
  status,
  headers: { 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' },
})
const failure = (message, status) => answer({ error: message }, status)
const plainObject = (value) => value === null || (
  typeof value === 'object' && !Array.isArray(value)
)
const isHash = (value) => typeof value === 'string' && /^[a-f0-9]{64}$/.test(value)
const digest = async (data) => Array.from(new Uint8Array(
  await crypto.subtle.digest('SHA-256', new TextEncoder().encode(data)),
)).map((byte) => byte.toString(16).padStart(2, '0')).join('')

export async function githubWriter(request, fetchImpl = fetch) {
  const auth = request.headers.get('Authorization') || ''
  const token = /^Bearer ([^\s]+)$/i.exec(auth)?.[1]
  if (!token) return null
  const headers = {
    Authorization: `Bearer ${token}`,
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
    'User-Agent': 'CSCEDRL-Worker',
  }
  // A GitHub App user token can read /user without account permissions.
  const user = await fetchImpl('https://api.github.com/user', { headers })
  if (!user.ok) return null
  const identity = await user.json()
  const login = identity?.login
  if (!SAFE_LOGIN.test(login || '')) return null

  // This endpoint requires ONLY Metadata:read on the selected repository.
  // It reports the collaborator's actual GitHub role, not the App's permissions.
  const permissionUrl = `https://api.github.com/repos/${GITHUB_REPO}/collaborators/${encodeURIComponent(login)}/permission`
  const permissionResponse = await fetchImpl(permissionUrl, { headers })
  if (!permissionResponse.ok) return null
  const result = await permissionResponse.json()
  if (!['admin', 'write'].includes(result?.permission)) return null
  return login.toLowerCase()
}

const extractBody = async (request) => {
  const length = Number(request.headers.get('content-length') || '0')
  if (length > MAX_REQUEST_BYTES) return null
  const text = await request.text()
  if (new TextEncoder().encode(text).length > MAX_REQUEST_BYTES) return null
  try {
    const value = JSON.parse(text)
    if (value && typeof value === 'object' && !Array.isArray(value)) return value
  } catch {}
  return null
}

const authorizeUpload = async (request, body, db) => {
  const token = request.headers.get('X-Upload-Token') || ''
  if (!/^[A-Za-z0-9_-]{32,128}$/.test(token)) return null
  const runId = body.runId
  if (typeof runId !== 'string' || !/^[A-Za-z0-9._-]{1,120}$/.test(runId)) return null
  const tokenHash = await digest(token)
  return db.collection('runs').findOne({
    _id: runId,
    publishState: 'uploading',
    uploadTokenHash: tokenHash,
  })
}

const newToken = () => {
  const raw = new Uint8Array(32)
  crypto.getRandomValues(raw)
  return Array.from(raw).map((byte) => byte.toString(16).padStart(2, '0')).join('')
}

export async function handleUpload(request, db, fetchImpl = fetch, verifiedLogin = null) {
  const pathname = new URL(request.url).pathname
  if (!['/api/publish/start', '/api/publish/chunk', '/api/publish/finish'].includes(pathname)) {
    return failure('Unknown upload endpoint', 404)
  }
  const expectedMethod = pathname.endsWith('/chunk') ? 'PUT' : 'POST'
  if (request.method !== expectedMethod) return failure('Method not allowed', 405)
  const body = await extractBody(request)
  if (!body) return failure('Invalid or oversized JSON body', 413)

  if (pathname.endsWith('/start')) {
    const login = verifiedLogin || await githubWriter(request, fetchImpl)
    if (!login) return failure('GitHub authentication and repository write access are required', 403)
    const { sourceRunId, sha256, eventCount } = body
    if (!SAFE_RUN.test(sourceRunId || '') || !isHash(sha256)
      || !Number.isSafeInteger(eventCount) || eventCount <= 0) {
      return failure('Invalid replay metadata', 400)
    }
    if (['runManifest', 'selectionPlan', 'finalSummary', 'verdict', 'replayManifest']
      .some((key) => !plainObject(body[key]))) return failure('Invalid replay artifacts', 400)
    const runId = `${login}__${sourceRunId}`
    if (runId.length > 120) return failure('Run name is too long for GitHub login', 400)
    const runs = db.collection('runs')
    const prior = await runs.findOne({ _id: runId })
    if (prior?.publishState === 'deleting') {
      return failure('Run is being deleted; retry when deletion finishes', 409)
    }
    if (prior?.publishState === 'ready') {
      return prior.sha256 === sha256
        ? answer({ status: 'unchanged', runId })
        : failure('Run ID already published with different content; use a new experiment ID', 409)
    }
    if (prior && prior.sha256 !== sha256) {
      return failure('A different upload for this run is in progress', 409)
    }
    const token = newToken()
    const last = body.lastEvent
    if (!last || !Number.isSafeInteger(last.sequence) || last.sequence <= 0)
      return failure('Missing final replay event context', 400)
    const manifest = body.runManifest || {}
    await db.collection('replay_chunks').createIndex({ runId: 1, chunkIndex: 1 })
    await runs.updateOne({ _id: runId }, { $set: {
      runId, sourceRunId, owner: login, sha256,
      publishState: 'uploading', uploadTokenHash: await digest(token),
      eventCount, status: String(manifest.status || 'interrupted'),
      profile: manifest.profile ?? null, currentPhase: last.phase ?? null,
      currentAlgorithm: last.algorithm ?? null, currentSeed: last.seed ?? null,
      currentTimestep: last.timestep ?? null, lastSequence: last.sequence,
      runManifest: body.runManifest ?? null, selectionPlan: body.selectionPlan ?? null,
      finalSummary: body.finalSummary ?? null, verdict: body.verdict ?? null,
      replayManifest: body.replayManifest ?? null,
    } }, { upsert: true })
    return answer({ status: 'uploading', runId, uploadToken: token })
  }

  const run = await authorizeUpload(request, body, db)
  if (!run) return failure('Missing, invalid, or expired upload authorization', 403)

  if (pathname.endsWith('/chunk')) {
    const { chunkIndex, events } = body
    if (!Number.isSafeInteger(chunkIndex) || chunkIndex < 0
      || chunkIndex >= Math.ceil(run.eventCount / MAX_CHUNK_EVENTS)
      || !Array.isArray(events) || events.length < 1 || events.length > MAX_CHUNK_EVENTS) {
      return failure('Invalid event chunk', 400)
    }
    const expectedLength = Math.min(MAX_CHUNK_EVENTS, run.eventCount - chunkIndex * MAX_CHUNK_EVENTS)
    if (events.length !== expectedLength) return failure('Chunk length does not match replay size', 400)
    let prior = 0
    for (const event of events) {
      if (!event || typeof event !== 'object' || Array.isArray(event)
        || !Number.isSafeInteger(event.sequence) || event.sequence <= prior
        || event.run_id !== run.sourceRunId) return failure('Invalid or unordered event sequence', 400)
      prior = event.sequence
    }
    const chunkHash = await digest(JSON.stringify(events))
    const chunks = db.collection('replay_chunks')
    const id = `${run.runId}:${chunkIndex}`
    const saved = await chunks.findOne({ _id: id }, { projection: { chunkHash: 1 } })
    if (saved && saved.chunkHash !== chunkHash) {
      return failure('Chunk already uploaded with different contents', 409)
    }
    await chunks.replaceOne({ _id: id }, {
      _id: id, runId: run.runId, chunkIndex,
      firstSequence: events[0].sequence, lastSequence: events.at(-1).sequence,
      eventCount: events.length, chunkHash, events,
    }, { upsert: true })
    return answer({ status: 'stored', chunkIndex })
  }

  const total = Math.ceil(run.eventCount / MAX_CHUNK_EVENTS)
  const saved = await db.collection('replay_chunks').find(
    { runId: run.runId },
    { projection: { _id: 0, chunkIndex: 1, firstSequence: 1, lastSequence: 1, eventCount: 1 } },
  ).sort({ chunkIndex: 1 }).toArray()
  if (saved.length !== total) return failure('Missing replay chunks; retry publication', 409)
  let lastSequence = 0
  let eventCount = 0
  for (let i = 0; i < total; i += 1) {
    const chunk = saved[i]
    if (chunk.chunkIndex !== i || !Number.isSafeInteger(chunk.firstSequence)
      || chunk.firstSequence <= lastSequence || chunk.lastSequence < chunk.firstSequence) {
      return failure('Invalid replay chunk order', 409)
    }
    eventCount += chunk.eventCount
    lastSequence = chunk.lastSequence
  }
  if (eventCount !== run.eventCount || lastSequence !== run.lastSequence) {
    return failure('Replay validation mismatch; run not published', 409)
  }
  const updated = await db.collection('runs').updateOne({
    _id: run.runId, publishState: 'uploading', uploadTokenHash: run.uploadTokenHash,
  }, {
    $set: { publishState: 'ready', uploadedAt: new Date() },
    $unset: { uploadTokenHash: '' },
  })
  if (updated.modifiedCount !== 1) return failure('Upload session changed; retry', 409)
  return answer({ status: 'published', runId: run.runId, eventCount })
}

/** Permanently delete a published run and its replay chunks.
 * Any currently authorized GitHub repository writer may delete any run.
 * No upload-session token or public viewer credential grants this ability.
 */
export async function handleDelete(request, db, verifiedLogin) {
  if (request.method !== 'DELETE') return failure('Method not allowed', 405)
  if (!verifiedLogin || !SAFE_LOGIN.test(verifiedLogin)) {
    return failure('GitHub repository write access required', 403)
  }
  const path = new URL(request.url).pathname
  const match = /^\/api\/publish\/runs\/([^/]+)$/.exec(path)
  if (!match) return failure('Unknown deletion endpoint', 404)
  let runId
  try { runId = decodeURIComponent(match[1]) } catch { return failure('Invalid run ID', 400) }
  if (!/^[A-Za-z0-9._-]{1,120}$/.test(runId)) return failure('Invalid run ID', 400)

  const runs = db.collection('runs')
  const prior = await runs.findOne({ _id: runId })
  if (!prior) return failure('Published run does not exist', 404)
  // Do not race against a writer that is still publishing chunks.
  if (prior.publishState !== 'ready') return failure('Run is not ready for deletion', 409)
  const locked = await runs.updateOne(
    { _id: runId, publishState: 'ready' },
    { $set: { publishState: 'deleting' } },
  )
  if (locked.modifiedCount !== 1) return failure('Run changed; retry deletion', 409)

  // Marking the run as deleting hides it from all public read routes before
  // removing any chunks. A failed delete stays hidden, not partially readable.
  const removedChunks = await db.collection('replay_chunks').deleteMany({ runId })
  const removedRun = await runs.deleteOne({ _id: runId, publishState: 'deleting' })
  if (removedRun.deletedCount !== 1) return failure('Run changed during deletion', 409)
  return answer({ status: 'deleted', runId, deletedBy: verifiedLogin,
    deletedChunks: removedChunks.deletedCount })
}
