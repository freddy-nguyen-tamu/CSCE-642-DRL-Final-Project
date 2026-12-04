import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const root = new URL('../../', import.meta.url);
const load = (name) => JSON.parse(readFileSync(new URL(name, root), 'utf8'));

test('Wrangler declares Workers Previews for branch builds', () => {
  const config = load('wrangler.jsonc');
  assert.deepEqual(config.previews, {});
  assert.equal(config.assets.binding, 'ASSETS');
  assert.equal(config.assets.directory, './rl_trading/visualizer/frontend/dist');
});

test('repository Cloudflare scripts build the separate Vue frontend', () => {
  const scripts = load('package.json').scripts;
  assert.match(scripts.build, /frontend install/);
  assert.match(scripts.build, /frontend run build/);
  assert.match(scripts.preview, /npm run build && wrangler preview/);
  assert.match(scripts.deploy, /npm run build && wrangler deploy/);
});


test('Cloudflare Bun install builds frontend even when preview Build command is None', () => {
  const scripts = load('package.json').scripts;
  assert.equal(scripts.postinstall, 'npm run build');
  assert.match(scripts.build, /frontend install/);
  assert.match(scripts.build, /frontend run build/);
  assert.equal(load('wrangler.jsonc').assets.directory, './rl_trading/visualizer/frontend/dist');
});
