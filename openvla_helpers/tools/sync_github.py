"""Send this folder to GitHub: new, changed, moved and deleted files.

    git sync                  now, with an automatic message
    git sync "what changed"   now, with your own message
    git sync --check          only show what would be sent
    git sync --setup          once per computer: turns on the output filter and the `git sync` command

A daily timer runs it with --auto. What keeps the repository small and safe:
  - .gitignore leaves out data, models, results, archive, thesis and external code
  - notebook outputs are stripped (strip_notebook_outputs.py); the local notebooks keep them
  - files above MAX_FILE_MB, and other git repositories copied into this folder, are left out with a warning
  - unpublished notebooks and jobs are listed in .gitignore and stay local
  - nothing is sent if something looks like a password or token, or if one sync is above MAX_SYNC_MB

Use `git sync` instead of `git pull` here: a plain pull replaces notebooks and loses their outputs.
Pause the timer with `systemctl --user disable --now force-vla-sync.timer`.
"""
import argparse
import fcntl
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "main"
REMOTE_BRANCH = f"origin/{BRANCH}"
MAX_FILE_MB = 5
MAX_SYNC_MB = 30
SECRET = re.compile(
    rb"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|sk-[A-Za-z0-9_-]{20,}"
    rb"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}|BEGIN [A-Z ]*PRIVATE KEY"
    rb"|(?i:api_?key|token|password|secret)\s*=\s*\\?[\"'][^\"'\\\s]{12,}"
)


class SyncError(Exception):
    pass


def git(*args, check=True, binary=False, stdin=None):
    done = subprocess.run(["git", *args], cwd=ROOT, input=stdin, capture_output=True)
    if check and done.returncode:
        raise SyncError(f"git {args[0]} failed:\n{done.stderr.decode(errors='replace').strip()}")
    return done.stdout if binary else done.stdout.decode(errors="replace").strip()


def names(*args):
    return [name for name in git(*args, "-z").split("\0") if name]


def setup():
    git("config", "filter.nbstrip.clean", "python3 openvla_helpers/tools/strip_notebook_outputs.py")
    git("config", "filter.nbstrip.smudge", "cat")
    git("config", "filter.nbstrip.required", "true")  # never fall back to committing the outputs
    git("config", f"branch.{BRANCH}.remote", "origin")
    git("config", f"branch.{BRANCH}.merge", f"refs/heads/{BRANCH}")
    git("config", "alias.sync", "!python3 openvla_helpers/tools/sync_github.py")


def stage():
    """Stage everything that may be sent. Returns [(status, path)] and the warnings."""
    git("add", "-A")
    warnings, total, blobs = [], 0, []
    for entry in names("diff", "--cached", "--raw", "--no-renames", "--no-abbrev"):
        if entry.startswith(":"):
            _, mode, _, blob, status = entry.split()
            continue
        path = entry
        if status == "D":
            continue
        if mode == "160000":
            git("reset", "-q", "--", path)
            warnings.append(f"left out {path}: it is a git repository of its own (put it in external/)")
            continue
        size = int(git("cat-file", "-s", blob)) / 1e6
        if size > MAX_FILE_MB:
            git("reset", "-q", "--", path)
            warnings.append(f"left out {path}: {size:.1f} MB (limit {MAX_FILE_MB} MB)")
            continue
        total += size
        blobs.append((path, blob))
    secrets = [path for path, blob in blobs if SECRET.search(git("cat-file", "blob", blob, binary=True))]
    if secrets:
        raise SyncError("nothing sent, this looks like a password or token in:\n  " + "\n  ".join(secrets))
    if total > MAX_SYNC_MB:
        raise SyncError(f"nothing sent, {total:.0f} MB of new files (limit {MAX_SYNC_MB} MB). "
                        "Add the large ones to .gitignore.")
    changed = names("diff", "--cached", "--name-status", "--no-renames")
    return list(zip(changed[::2], changed[1::2])), warnings


def automatic_message(changes):
    if len(changes) <= 3:
        return "Update " + ", ".join(dict.fromkeys(Path(path).name for _, path in changes))
    places = sorted({path.split("/")[0] for _, path in changes})
    more = f" and {len(places) - 4} more" if len(places) > 4 else ""
    return f"Update {', '.join(places[:4])}{more} ({len(changes)} files)"


def take_remote_changes(auto):
    """Merge commits made elsewhere. Git writes such notebooks without outputs, so copy ours first."""
    if git("rev-list", "--count", f"HEAD..{REMOTE_BRANCH}") == "0":
        return
    if auto:
        raise SyncError("GitHub has changes that are not on this computer. Run `git sync` yourself to merge them.")
    changed = names("diff", "--name-only", f"HEAD...{REMOTE_BRANCH}")
    notebooks = [name for name in changed if name.endswith(".ipynb") and (ROOT / name).exists()]
    backup = ROOT / "archive" / "notebooks_before_pull" / datetime.now().strftime("%Y-%m-%d_%H%M%S")
    if notebooks:
        for name in notebooks:
            (backup / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / name, backup / name)
        print(f"{len(notebooks)} notebook(s) changed on GitHub; your copies with outputs are in {backup}")
    try:
        git("merge", "--no-edit", REMOTE_BRANCH)
    except SyncError as error:
        git("merge", "--abort", check=False)
        for name in notebooks:  # the abort leaves them without outputs
            shutil.copy2(backup / name, ROOT / name)
        raise SyncError(f"the same lines changed here and on GitHub, so nothing was merged or sent.\n{error}")
    print("Merged the changes from GitHub.")


def sync(message, auto, check_only):
    if git("branch", "--show-current") != BRANCH:
        raise SyncError(f"you are not on the {BRANCH} branch")
    if (ROOT / ".git/MERGE_HEAD").exists() or list((ROOT / ".git").glob("rebase-*")):
        raise SyncError("a merge or rebase is not finished")
    setup()
    git("fetch", "origin", BRANCH)
    try:
        changes, warnings = stage()
    except SyncError:
        git("reset", "-q")
        raise
    for warning in warnings:
        print("WARNING:", warning)
    if check_only:
        git("reset", "-q")
        print("\n".join(f"{status}  {path}" for status, path in changes) or "Nothing new to send.")
        return warnings
    if changes:
        git("commit", "-q", "-F", "-", stdin=(message or automatic_message(changes)).encode())
    take_remote_changes(auto)
    waiting = git("rev-list", "--count", f"{REMOTE_BRANCH}..HEAD")
    if waiting == "0":
        print("GitHub is already up to date.")
        return warnings
    git("push", "-q", "origin", BRANCH)
    print(f"Sent to GitHub: {git('log', '-1', '--format=%h %s')} ({len(changes)} files)")
    return warnings


def notify(text):
    if shutil.which("notify-send"):
        subprocess.run(["notify-send", "force-vla: GitHub sync", text[:300]], check=False, capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("message", nargs="?")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--auto", action="store_true")
    parser.add_argument("--setup", action="store_true")
    args = parser.parse_args()
    if args.setup:
        setup()
        print("Ready: use `git sync`.")
        return 0
    with open(ROOT / ".git/sync.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another sync is running.")
            return 1
        try:
            warnings = sync(args.message, args.auto, args.check)
        except SyncError as error:
            print("STOPPED:", error, file=sys.stderr)
            if args.auto:
                notify(f"Stopped: {error}")
            return 1
    if args.auto and warnings:
        notify("\n".join(warnings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
