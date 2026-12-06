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

import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

BRANCH = "gh-pages"
# GitHub Pages runs Jekyll unless told not to; it also skips files whose names
# start with "_" and can choke on binary trees.  One empty file removes the
# whole class of problem.
NOJEKYLL = ".nojekyll"


class PublishError(RuntimeError):
    pass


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


def stage_tree(src: str | Path, dest: str | Path) -> list[Path]:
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
    return written


def publish(src: str | Path, remote: str | None = None, branch: str = BRANCH,
            message: str | None = None, author: str | None = None,
            email: str | None = None, dry_run: bool = False,
            workdir: str | Path | None = None) -> dict:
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

    env = _identity_env(author, email)
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="ppv2-pub-"))
    repo = tmp / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True)

    files = stage_tree(src, repo)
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


def _stamp(root_json: Path) -> str:
    try:
        import json
        return str(json.loads(root_json.read_text(encoding="utf-8")).get(
            "timestamp", "unknown"))
    except Exception:                                   # noqa: BLE001 - defensive
        return "unknown"
