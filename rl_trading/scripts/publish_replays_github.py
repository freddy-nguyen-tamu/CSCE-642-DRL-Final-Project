"""Publish local replays using *only* a GitHub repository collaborator login.

Cloudflare verifies the GitHub CLI identity has push access to the CSCEDRL
repository. It stores MongoDB writer credentials server-side; researchers never
receive a database account or URI.

Examples (from repository root):
  python rl_trading/scripts/publish_replays_github.py --url https://YOUR.workers.dev --all
  python rl_trading/scripts/publish_replays_github.py --url https://YOUR.workers.dev --run-id my_run

First run `gh auth login -h github.com -s repo`. Never print or commit the token.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from publish_replays_mongodb import PROJECT, RESULTS, VALID_NAME, bundle_for_run

CHUNK_SIZE = 100


def configured_worker_url() -> str:
    from_environment = os.environ.get("CSCEDRL_WORKER_URL", "").strip()
    if from_environment:
        return from_environment
    path = PROJECT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("CSCEDRL_WORKER_URL="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def github_token() -> str:
    try:
        result = subprocess.run(
            ["gh", "auth", "token", "-h", "github.com"],
            check=True, capture_output=True, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("GitHub CLI login required: gh auth login -h github.com -s repo") from exc
    token = result.stdout.strip()
    if not token or "\n" in token:
        raise RuntimeError("GitHub CLI returned an invalid credential")
    return token


def worker_request(base_url: str, endpoint: str, data: dict, *,
                   github: str | None = None, upload_token: str | None = None,
                   method: str = "POST") -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if github:
        headers["Authorization"] = f"Bearer {github}"
    if upload_token:
        headers["X-Upload-Token"] = upload_token
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > 1024 * 1024:
        raise ValueError("Replay upload request exceeds the 1 MiB safety limit")
    req = Request(base_url + endpoint, data=raw, headers=headers, method=method)
    try:
        with urlopen(req, timeout=45) as response:
            result = json.load(response)
    except HTTPError as exc:
        try:
            detail = json.loads(exc.read(2048)).get("error", "Request rejected")
        except (ValueError, TypeError):
            detail = "Request rejected"
        raise RuntimeError(f"Cloudflare returned HTTP {exc.code}: {detail}") from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach Cloudflare upload API: {type(exc).__name__}") from exc
    if not isinstance(result, dict):
        raise RuntimeError("Cloudflare returned an invalid response")
    return result


def publish_run(run_dir: Path, base_url: str, token: str) -> str:
    # This existing helper checks replay sequence, event provenance and SHA-256.
    bundle = bundle_for_run(run_dir, "github")
    events = bundle["events"]
    start = worker_request(base_url, "/api/publish/start", {
        "sourceRunId": bundle["sourceRunId"], "sha256": bundle["sha256"],
        "eventCount": len(events), "lastEvent": {
            key: events[-1].get(key) for key in
            ("sequence", "phase", "algorithm", "seed", "timestep")
        },
        **{key: bundle[key] for key in (
            "runManifest", "selectionPlan", "finalSummary", "verdict", "replayManifest"
        )},
    }, github=token)
    run_id = start["runId"]
    if start["status"] == "unchanged":
        print(f"unchanged: {run_id} ({len(events)} frames)", flush=True)
        return run_id
    upload_token = start["uploadToken"]
    for offset in range(0, len(events), CHUNK_SIZE):
        index = offset // CHUNK_SIZE
        chunk = events[offset:offset + CHUNK_SIZE]
        worker_request(base_url, "/api/publish/chunk", {
            "runId": run_id, "chunkIndex": index, "events": chunk,
        }, upload_token=upload_token, method="PUT")
        print(f"  uploaded {min(offset + len(chunk), len(events)):,}/{len(events):,} frames", flush=True)
    result = worker_request(base_url, "/api/publish/finish", {
        "runId": run_id,
    }, upload_token=upload_token)
    if result.get("status") != "published":
        raise RuntimeError("Cloudflare did not confirm publication")
    print(f"published: {run_id} ({len(events)} frames)", flush=True)
    return run_id


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish CSCEDRL replays using GitHub authorization")
    parser.add_argument("--url", default=configured_worker_url(),
                        help="Existing Cloudflare workers.dev origin; can set CSCEDRL_WORKER_URL")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--run-id", help="Local experiment run ID")
    selection.add_argument("--all", action="store_true", help="Publish all local replay runs")
    args = parser.parse_args(argv)
    parsed = urlsplit(args.url.strip().rstrip("/"))
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.path not in ("", "/"):
        parser.error("--url must be an HTTPS Cloudflare Worker origin without path or credentials")
    if args.run_id and not VALID_NAME.fullmatch(args.run_id):
        parser.error("--run-id must be a safe experiment directory name")
    paths = ([RESULTS / args.run_id] if args.run_id else sorted(RESULTS.iterdir()) if RESULTS.exists() else [])
    paths = [path for path in paths if path.is_dir() and (path / "replay/events.jsonl").is_file()]
    if not paths:
        print("No replay files were found", file=sys.stderr)
        return 2
    try:
        token = github_token()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    failed = False
    for run_dir in paths:
        try:
            publish_run(run_dir, args.url.strip().rstrip("/"), token)
        except (OSError, ValueError, RuntimeError) as exc:
            failed = True
            print(f"ERROR {run_dir.name}: {exc}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
