"""ppv2.publish -- put the pyramid on the web, as one commit, forever.

The published tree is ~20 MB and every run replaces all of it: the field is
one global time slice, clients only ever poll `root.json`, and a level file is
never fetched twice.  History is therefore pure cost -- a gh-pages branch that
accumulates one 20 MB commit per hour is 1 GB after two days, and GitHub Pages
starts refusing to build long before that.

So the branch is rebuilt from scratch on every run: `git init`, one commit,
force push.  The repository stays at one commit of ~20 MB for its whole life.
This is the same trick v1 used (`commit --amend` on an orphan branch), reduced
to its minimum -- an amend and a re-init produce the identical tree, and a
re-init cannot accidentally carry a parent along.

What is not here: any deciding.  By the time this runs the gate has passed and
the files are on disk; publication is a copy.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

BRANCH = "gh-pages"
# A manifest advertising one of these would point every client at a dead URL.
# Ported from v1, which learned it after substituting the literal string
# "owner" for the repo owner when GITHUB_REPOSITORY was unset: the result
# looked like a real host and would have shipped silently.
PLACEHOLDER_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "owner.github.io")
# GitHub Pages runs Jekyll unless told not to; it also skips files whose names
# start with "_" and can choke on binary trees.  One empty file removes the
# whole class of problem.
NOJEKYLL = ".nojekyll"


class PublishError(RuntimeError):
    pass


def check_manifest(root_json: Path, allow_placeholder: bool = False) -> dict:
    """Validate root.json before anything is staged.  Raises PublishError.

    Three refusals, all of them about not shipping a manifest the client
    cannot use: no baseUrl, no timestamp, or a baseUrl that is really our
    local placeholder.
    """
    try:
        data = json.loads(root_json.read_text(encoding="utf-8"))
    except Exception as exc:                            # noqa: BLE001 - defensive
        raise PublishError(f"{root_json} 不是合法 JSON：{exc}")
    if not isinstance(data, dict):
        raise PublishError(f"{root_json} 顶层不是对象")
    base_url = str(data.get("baseUrl") or "").strip()
    timestamp = str(data.get("timestamp") or "").strip()
    if not base_url:
        raise PublishError("root.json 没有 baseUrl，拒绝发布")
    if not timestamp:
        raise PublishError("root.json 没有 timestamp，拒绝发布")
    host = base_url.split("//", 1)[-1].split("/", 1)[0].split(":")[0]
    if host in PLACEHOLDER_HOSTS and not allow_placeholder:
        raise PublishError(
            f"root.json 的 baseUrl 是本地占位地址（{base_url}）。"
            f"设置 PPV2_PUBLIC_BASE_URL 后再发布，或加 --allow-placeholder "
            f"（仅限本地冒烟测试）")
    return data


def index_html(manifest: dict) -> str:
    """A default document for the site root.

    Not decorative: GitHub Pages 404s the site root without one, and the same
    requirement surfaced in v1 as an `swa deploy` failure *after* the whole
    tree had been uploaded.  It is also the only human-readable statement of
    which field is live.
    """
    ts = manifest.get("timestamp") or "(unknown)"
    base = (manifest.get("baseUrl") or "").rstrip("/")
    return f"""<!doctype html>
<html lang="zh">
<head><meta charset="utf-8"><title>polar-plus-v2 cloud field</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;margin:3rem auto;max-width:40rem;
padding:0 1rem;color:#222}}code{{background:#f2f2f2;padding:.1rem .3rem;
border-radius:3px}}</style></head>
<body>
<h1>polar-plus-v2 云场</h1>
<p>客户端只需要 <a href="root.json">root.json</a>；六面立方体的每一级都从清单里的
路径取。</p>
<ul>
  <li>已发布时刻：<code>{ts}</code></li>
  <li>清单：<a href="root.json">root.json</a></li>
  <li>示例面：<a href="L1/tau/pz.webp">L1/tau/pz.webp</a></li>
</ul>
<p>这一页只是给人看的；应用不请求它。</p>
</body></html>
"""


def _git(*args, cwd=None, check=True, env=None) -> subprocess.CompletedProcess:
    cmd = ["git", *args]
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False,
                          capture_output=True, text=True, env=env)
    if check and proc.returncode != 0:
        raise PublishError(f"git {' '.join(args)} 失败（{proc.returncode}）: "
                           f"{(proc.stderr or proc.stdout).strip()[:800]}")
    return proc


def remote_for(explicit: str | None = None) -> str | None:
    """Where to push, in order: explicit, PPV2_REMOTE, the CI repo + token."""
    if explicit:
        return explicit
    env_remote = (os.environ.get("PPV2_REMOTE") or "").strip()
    if env_remote:
        return env_remote
    repo = (os.environ.get("GITHUB_REPOSITORY") or "").strip()
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if repo and token:
        return f"https://x-access-token:{token}@github.com/{repo}.git"
    if repo:
        return f"https://github.com/{repo}.git"
    return None


def _identity_env(author: str | None, email: str | None) -> dict:
    env = dict(os.environ)
    env.setdefault("GIT_AUTHOR_NAME", author or "polar-plus-v2")
    env.setdefault("GIT_COMMITTER_NAME", author or "polar-plus-v2")
    env.setdefault("GIT_AUTHOR_EMAIL", email or "polar-plus-v2@users.noreply.github.com")
    env.setdefault("GIT_COMMITTER_EMAIL", email or "polar-plus-v2@users.noreply.github.com")
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def stage_tree(src: str | Path, dest: str | Path,
               manifest: dict | None = None) -> list[Path]:
    """Copy the built tree into ``dest`` and add .nojekyll.

    Returns the files copied.  Only regular files are copied; no symlinks, so
    what is published is exactly what was built.
    """
    src, dest = Path(src), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        written.append(rel)
    nj = dest / NOJEKYLL
    nj.write_bytes(b"")
    written.append(Path(NOJEKYLL))
    if manifest is not None:
        idx = dest / "index.html"
        idx.write_text(index_html(manifest), encoding="utf-8")
        written.append(Path("index.html"))
    return written


def publish(src: str | Path, remote: str | None = None, branch: str = BRANCH,
            message: str | None = None, author: str | None = None,
            email: str | None = None, dry_run: bool = False,
            workdir: str | Path | None = None,
            allow_placeholder: bool = False) -> dict:
    """Rebuild ``branch`` as a single commit of ``src`` and force push it.

    ``dry_run`` (or no remote at all) commits locally and stops, which is what
    the tests exercise: the tree, the branch shape and the commit message are
    all decided here, and only the push is skipped.
    """
    src = Path(src)
    if not src.is_dir():
        raise PublishError(f"{src} 不是目录")
    root_json = src / "root.json"
    if not root_json.is_file():
        raise PublishError(f"{root_json} 不存在，拒绝发布一个没有清单的目录")
    manifest = check_manifest(root_json, allow_placeholder=allow_placeholder)

    env = _identity_env(author, email)
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="ppv2-pub-"))
    repo = tmp / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)

    files = stage_tree(src, repo, manifest)
    _git("init", "-q", "-b", branch, cwd=repo, env=env)
    _git("add", "-A", cwd=repo, env=env)
    msg = message or f"cloud field {_stamp(root_json)}"
    _git("commit", "-q", "-m", msg, cwd=repo, env=env)
    sha = _git("rev-parse", "HEAD", cwd=repo, env=env).stdout.strip()

    result = {"sha": sha, "branch": branch, "files": len(files),
              "bytes": int(sum((repo / f).stat().st_size for f in files)),
              "repo": str(repo), "pushed": False, "remote": remote}

    if dry_run:
        logger.info("dry-run：已在 %s 建立单提交分支 %s（%d 个文件）",
                    repo, branch, len(files))
        return result

    target = remote or remote_for()
    if not target:
        logger.warning("没有配置远端，只在本地建立了提交 %s", sha)
        result["note"] = "无远端"
        return result

    _git("push", "--force", "--quiet", target, f"HEAD:refs/heads/{branch}",
         cwd=repo, env=env)
    result["pushed"] = True
    result["remote"] = _redact(target)
    logger.info("已发布 %s -> %s（%d 个文件，%.1f MB）", sha[:12],
                result["remote"], len(files), result["bytes"] / 1e6)
    return result


def _redact(url: str) -> str:
    """Drop a token from a remote URL before it reaches a log."""
    if "@" in url and "://" in url:
        head, tail = url.split("://", 1)
        cred, host = tail.split("@", 1)
        return f"{head}://***@{host}"
    return url


def main(argv=None) -> int:
    """`python -m ppv2.publish --dir out_field` -- publish a tree already built.

    Exists because the tree is not finished when the field is: storms.json and
    aurora.json are attached afterwards (see `ppv2.sidecars`), and a publish
    path that could only run inside the build would have to publish first and
    amend later.
    """
    import argparse

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser(description="publish a built field tree")
    p.add_argument("--dir", required=True, help="the built tree (has root.json)")
    p.add_argument("--remote", default="", help="git remote (default: derived)")
    p.add_argument("--branch", default=BRANCH)
    p.add_argument("--message", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-placeholder", action="store_true")
    a = p.parse_args(argv)

    try:
        res = publish(a.dir, remote=(a.remote or None), branch=a.branch,
                      message=(a.message or None), dry_run=a.dry_run,
                      allow_placeholder=a.allow_placeholder)
    except PublishError as exc:
        print(f"发布失败：{exc}")
        return 1
    print(f"{'已推送' if res['pushed'] else '未推送'} {res['sha'][:12]} "
          f"{res['files']} 个文件 {res['bytes'] / 1e6:.2f} MB "
          f"-> {res.get('remote') or res.get('note') or '本地'}")
    return 0


def _stamp(root_json: Path) -> str:
    try:
        return str(json.loads(root_json.read_text(encoding="utf-8")).get(
            "timestamp", "unknown"))
    except Exception:                                   # noqa: BLE001 - defensive
        return "unknown"


if __name__ == "__main__":
    import sys
    sys.exit(main())
