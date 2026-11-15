import { MongoClient } from 'mongodb'
import { apiError, handleReplayApi, validReadKey } from './routes.js'
import { githubWriter, handleUpload } from './upload.js'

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

    if (url.pathname === '/api/health') {
      return Response.json({
        status: env.MONGODB_URI && env.REPLAY_ACCESS_KEY ? 'configured' : 'setup_required',
        service: 'cscedrl-cloudflare-mongodb',
      }, { headers: { 'Cache-Control': 'no-store' } })
    }

    const uploading = url.pathname.startsWith('/api/publish/')
    if (uploading && !env.MONGODB_WRITE_URI) {
      return apiError('Upload service is not configured', 503)
    }
    if (!uploading) {
      if (!env.MONGODB_URI || !env.REPLAY_ACCESS_KEY) {
        return apiError('MongoDB or replay access key is not configured in Cloudflare secrets.', 503)
      }
      if (!(await validReadKey(request.headers.get('X-Replay-Key') || '', env.REPLAY_ACCESS_KEY))) {
        return apiError('Enter the shared replay access key to browse published experiments.', 401)
      }
    }

    // Authenticate the user against the exact GitHub repository before
    // opening a database connection. No shared MongoDB password is needed.
    let verifiedLogin = null
    if (uploading && url.pathname === '/api/publish/start') {
      try {
        verifiedLogin = await githubWriter(request)
      } catch (error) {
        console.error('GitHub repository permission check failed:', error?.name || 'error')
        return apiError('GitHub authentication service unavailable', 503)
      }
      if (!verifiedLogin) return apiError('GitHub repository write access required', 403)
    }
    if (uploading && url.pathname !== '/api/publish/start'
      && !request.headers.get('X-Upload-Token')) {
      return apiError('Upload session token is required', 403)
    }

    let client
    try {
      client = new MongoClient(uploading ? env.MONGODB_WRITE_URI : env.MONGODB_URI, clientOptions)
      await client.connect()
      const db = client.db(env.MONGODB_DATABASE || 'cscedrl')
      return uploading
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
