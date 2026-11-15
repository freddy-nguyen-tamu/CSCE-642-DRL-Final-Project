import { MongoClient } from 'mongodb'
import { apiError, handleReplayApi } from './routes.js'
import { handleDelete, handleUpload } from './upload.js'
import { authorizedGithubWriter, handleAuth } from './auth.js'

const clientOptions = {
  maxPoolSize: 1,
  minPoolSize: 0,
  serverSelectionTimeoutMS: 5000,
  connectTimeoutMS: 5000,
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url)
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request)

    if (url.pathname.startsWith('/api/auth/')) return handleAuth(request, env)

    if (url.pathname === '/api/health') {
      return Response.json({
        status: env.MONGODB_URI ? 'configured' : 'setup_required',
        service: 'cscedrl-cloudflare-mongodb',
        publishing: env.MONGODB_WRITE_URI ? 'configured' : 'setup_required',
      }, { headers: { 'Cache-Control': 'no-store' } })
    }

    // Published replays are public. No viewer key, GitHub login, or database
    // credentials are ever required by a guest (or shipped in the Vue bundle).
    const publishing = url.pathname.startsWith('/api/publish/')
    if (!publishing && !env.MONGODB_URI) {
      return apiError('MongoDB reader is not configured in Cloudflare secrets.', 503)
    }
    if (publishing && !env.MONGODB_WRITE_URI) {
      return apiError('Publishing service is not configured in Cloudflare secrets.', 503)
    }

    const deleting = /^\/api\/publish\/runs\/[^/]+$/.test(url.pathname)
    const starting = url.pathname === '/api/publish/start'
    const sessionOperation = url.pathname === '/api/publish/chunk' || url.pathname === '/api/publish/finish'
    if (publishing && !starting && !sessionOperation && !deleting) {
      return apiError('Unknown publishing endpoint', 404)
    }
    if (publishing && ((deleting && request.method !== 'DELETE')
      || (starting && request.method !== 'POST')
      || (url.pathname === '/api/publish/chunk' && request.method !== 'PUT')
      || (url.pathname === '/api/publish/finish' && request.method !== 'POST'))) {
      return apiError('Method not allowed', 405)
    }

    // Upload-start and deletion must be authorized against GitHub on every
    // request. Short-lived upload tokens work only for chunks of a begun run.
    let verifiedLogin = null
    if (starting || deleting) {
      try {
        verifiedLogin = await authorizedGithubWriter(request, env)
      } catch (error) {
        console.error('GitHub repository permission check failed:', error?.name || 'error')
        return apiError('GitHub authentication service unavailable', 503)
      }
      if (!verifiedLogin) return apiError('GitHub repository write access required', 403)
    }
    if (sessionOperation && !request.headers.get('X-Upload-Token')) {
      return apiError('Upload session token is required', 403)
    }

    let client
    try {
      client = new MongoClient(publishing ? env.MONGODB_WRITE_URI : env.MONGODB_URI, clientOptions)
      await client.connect()
      const db = client.db(env.MONGODB_DATABASE || 'cscedrl')
      if (deleting) return await handleDelete(request, db, verifiedLogin)
      return publishing
        ? await handleUpload(request, db, fetch, verifiedLogin)
        : await handleReplayApi(request, db)
    } catch (error) {
      console.error('Replay API database or publication request failed:', error?.name || 'error')
      return apiError('Replay storage is unavailable. Check MongoDB connectivity and Worker secrets.', 503)
    } finally {
      if (client) await client.close().catch(() => {})
    }
  },
}
