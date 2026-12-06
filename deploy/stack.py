"""Build, start and test the NovaOps containers (Milestone 9).

    python -m deploy.stack up            build images tagged with the commit SHA, start, wait, smoke-test
    python -m deploy.stack test          smoke-test the stack that is running
    python -m deploy.stack down          stop it (keeps the state volume)
    python -m deploy.stack down --volumes   ... and delete the state volume

"Done when the deployed images are the ones you tested, and no application container holds
model credentials" (Milestone 9). This script is how both are shown, not asserted:

  - the tag is the commit SHA (git rev-parse). A clean SHA tag that already exists is reused,
    never rebuilt: the same tag always means the same image. Uncommitted changes get a
    `-dirty` tag, and the report says so;
  - the smoke test runs against the RUNNING containers, and then the report records, per
    service, the running container's image id next to the id of the SHA-tagged image and its
    revision label. They must be equal;
  - inside every application container: no AWS_* variable and no AWS credentials boto3 can
    find. Inside the gateway: the AWS variables exist (names only are printed).

Writes evals/results/deploy.json.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

import config

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "evals" / "results"
API = "http://127.0.0.1:8000"
APP_SERVICES = ("mcp", "api", "worker", "ui")
IMAGES = {"gateway": "novaops-gateway", "mcp": "novaops-mcp", "api": "novaops-api", "worker": "novaops-worker",
          "ui": "novaops-api"}


def sh(*args, check=True, env=None, capture=True) -> str:
    out = subprocess.run(list(args), cwd=ROOT, env=env, text=True, encoding="utf-8",
                         capture_output=capture)
    if check and out.returncode != 0:
        raise SystemExit(f"$ {' '.join(args)}\n{(out.stderr or '')[-3000:]}")
    return (out.stdout or "").strip()


def tag() -> tuple[str, bool]:
    sha = sh("git", "rev-parse", "--short=12", "HEAD")
    dirty = bool(sh("git", "status", "--porcelain"))
    return (f"{sha}-dirty" if dirty else sha), dirty


def compose_env(t: str) -> dict:
    # passed through to docker compose untouched (PATH, Docker settings); nothing here is read
    return {**os.environ, "NOVAOPS_TAG": t}


def image_exists(ref: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", ref], capture_output=True).returncode == 0


def up(args) -> int:
    sh("docker", "info", "--format", "{{.ServerVersion}}")
    t, dirty = tag()
    env = compose_env(t)
    print(f"tag {t}" + ("   (uncommitted changes: commit first for the graded run)" if dirty else ""))
    if not dirty and all(image_exists(f"{img}:{t}") for img in set(IMAGES.values())):
        print("images for this commit already exist: reusing them, not rebuilding")
    else:
        print("building images (the first build takes several minutes)...")
        sh("docker", "compose", "build", env=env, capture=False)
    print("starting and waiting for every health check (the first start embeds the corpus)...")
    sh("docker", "compose", "up", "-d", "--wait", "--wait-timeout", "600", env=env, capture=False)
    return test(args, t)


def wait_ready(timeout=300) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        try:
            r = httpx.get(f"{API}/ready", timeout=5)
            last = r.json()
            if r.status_code == 200:
                return last
        except httpx.HTTPError as exc:
            last = {"error": str(exc)}
        time.sleep(3)
    return last


def check(results: list, name: str, ok: bool, detail="") -> None:
    results.append({"check": name, "passed": bool(ok), "detail": str(detail)[:500]})
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {'' if ok else str(detail)[:300]}")


def smoke(results: list) -> None:
    ready = wait_ready()
    check(results, "ready: tool server, gateway, database", ready.get("status") == "ready", ready)
    check(results, "health is liveness only", httpx.get(f"{API}/health", timeout=5).json() == {"status": "ok"})
    r = httpx.post(f"{API}/v1/turn", json={"message": " ", "caller_id": "E001", "user_group": "UG_REGULAR"}, timeout=10)
    check(results, "blank message rejected before any workflow (422)", r.status_code == 422, r.text)
    r = httpx.post(f"{API}/v1/turn", content=b"x" * 300_000, headers={"content-type": "application/json"}, timeout=10)
    check(results, "oversized body rejected (413)", r.status_code == 413, r.text)
    r = httpx.post(f"{API}/v1/turn", json={"message": "hi", "caller_id": "E001", "user_group": "UG_IT"}, timeout=10)
    check(results, "caller in the wrong group rejected (403)", r.status_code == 403, r.text)

    r = httpx.post(f"{API}/v1/turn", timeout=240, json={
        "message": "How many days of notice does the remote work policy require before working abroad?",
        "caller_id": "E001", "user_group": "UG_REGULAR"})
    body = r.json() if r.status_code == 200 else {"status": r.status_code, "text": r.text}
    check(results, "a real agent turn through the gateway: completed, cited",
          r.status_code == 200 and body.get("state") == "completed" and body.get("citations"), body)

    source = config.VENDOR_DIR / "sources" / "procurement_email_chain.md"
    r = httpx.post(f"{API}/v1/vendor/extract", timeout=240, json={
        "document": source.read_text(encoding="utf-8"), "source_type": "email_chain", "source_id": "deploy-smoke"})
    body = r.json() if r.status_code == 200 else {"status": r.status_code, "text": r.text}
    check(results, "vendor extraction through the gateway: needs_human, payment_terms missing",
          body.get("state") == "needs_human" and body.get("result", {}).get("missing_required_fields") == ["payment_terms"],
          body.get("result", {}).get("missing_required_fields", body))

    r = httpx.post(f"{API}/v1/renewal/inbox", json={"kind": "schedule", "as_of": "2026-07-01"}, timeout=10)
    check(results, "renewal schedule queued by the API (202, pending)", r.status_code == 202 and r.json()["state"] == "pending", r.text)
    inbox_id = r.json().get("inbox_id")
    deadline, item = time.time() + 300, None
    while time.time() < deadline:
        status = httpx.get(f"{API}/v1/renewal/status", timeout=10).json()
        item = next((i for i in status["inbox"] if i["inbox_id"] == inbox_id), None)
        if item and item["state"] in ("done", "failed"):
            break
        time.sleep(3)
    runs = [x["run_id"] for x in status.get("runs", [])]
    check(results, "the WORKER (not the API) ran it: RR-WEBEX-2026 opened",
          item and item["state"] == "done" and "RR-WEBEX-2026" in runs, {"item": item, "runs": runs})


def credentials(results: list, env: dict) -> dict:
    probe = ("import os, boto3, json; print(json.dumps({'aws_env': sorted(k for k in os.environ if k.startswith('AWS_')),"
             " 'boto3_finds_credentials': boto3.Session().get_credentials() is not None}))")
    seen = {}
    for svc in APP_SERVICES:
        out = json.loads(sh("docker", "compose", "exec", "-T", svc, "python", "-c", probe, env=env).splitlines()[-1])
        seen[svc] = out
        check(results, f"{svc}: no model credentials", not out["aws_env"] and not out["boto3_finds_credentials"], out)
    names = sh("docker", "compose", "exec", "-T", "gateway", "python", "-c",
               "import os; print(sorted(k for k in os.environ if k.startswith('AWS_')))", env=env)
    seen["gateway"] = {"aws_env": names}
    check(results, "gateway: the only container with AWS credentials", "AWS_ACCESS_KEY_ID" in names, names)
    return seen


def identity(results: list, t: str, env: dict) -> dict:
    report = {}
    for svc, img in IMAGES.items():
        cid = sh("docker", "compose", "ps", "-q", svc, env=env)
        running = sh("docker", "inspect", "--format", "{{.Image}}", cid)
        tagged = sh("docker", "image", "inspect", "--format", "{{.Id}}", f"{img}:{t}")
        label = sh("docker", "image", "inspect", "--format",
                   "{{index .Config.Labels \"org.opencontainers.image.revision\"}}", f"{img}:{t}")
        user = sh("docker", "image", "inspect", "--format", "{{.Config.User}}", f"{img}:{t}")
        report[svc] = {"image": f"{img}:{t}", "image_id": tagged, "running_image_id": running, "revision": label,
                       "user": user}
        check(results, f"{svc}: running image == tested {img}:{t} (revision {label}), non-root user '{user}'",
              running == tagged and label == t and user not in ("", "root", "0"), report[svc])
    return report


def test(args, t: str | None = None) -> int:
    t = t or tag()[0]
    env = compose_env(t)
    results: list = []
    print(f"\nsmoke test against the running stack (tag {t})")
    smoke(results)
    creds = credentials(results, env)
    images = identity(results, t, env)
    passed = sum(r["passed"] for r in results)
    print(f"\n{passed}/{len(results)} checks passed")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "deploy.json").write_text(json.dumps({
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "tag": t, "dirty": t.endswith("-dirty"),
        "passed": passed, "total": len(results), "checks": results, "credentials": creds, "images": images},
        indent=1), encoding="utf-8")
    return 0 if passed == len(results) else 1


def down(args) -> int:
    env = compose_env(tag()[0])
    sh("docker", "compose", "down", *(["--volumes"] if args.volumes else []), env=env, capture=False)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m deploy.stack")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("up")
    sub.add_parser("test")
    d = sub.add_parser("down")
    d.add_argument("--volumes", action="store_true")
    args = p.parse_args()
    return {"up": up, "test": test, "down": down}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
