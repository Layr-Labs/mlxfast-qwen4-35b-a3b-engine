#!/bin/sh
#
# runner-hook-verify-workflow-pin.sh -- ACTIONS_RUNNER_HOOK_JOB_STARTED guard
#
# Install on each self-hosted ranked runner by setting in the runner's `.env`:
#   ACTIONS_RUNNER_HOOK_JOB_STARTED=/opt/mlxfast/hooks/runner-hook-verify-workflow-pin.sh
#
# Production configuration is read EXCLUSIVELY from a root-owned, non-group/world-
# writable config file at /etc/mlxfast/workflow-pin.conf (never from workflow-
# controllable environment variables):
#   TRUSTED_REPO=/opt/mlxfast/trusted-repo.git
#   TRUSTED_MAIN_REF=refs/heads/main
#   FETCH_REMOTE=origin
#
# Hardened execution environment:
#   - Uses POSIX #!/bin/sh (ignores BASH_ENV / ENV on non-interactive startup).
#   - Immediately re-execs itself via /usr/bin/env -i PATH=/usr/bin:/bin,
#     keeping ONLY safe GITHUB_SHA / RUNNER_TEMP / TMPDIR variables and
#     stripping BASH_ENV, ENV, PYTHONPATH, PYTHONSTARTUP, PYTHONHOME, LD_*,
#     DYLD_*, GIT_*, and MLXFAST_*.
#   - Invokes /usr/bin/python3 -I (isolated mode) and /usr/bin/git by absolute
#     path when present.
#
# GitHub Actions executes ACTIONS_RUNNER_HOOK_JOB_STARTED BEFORE any step of
# the dispatched workflow runs (with zero CLI arguments). This hook verifies,
# fail-closed, that the dispatched commit (GITHUB_SHA):
#   1. Matches protected `main` identically (mode, object type, blob SHA, and
#      exact path set) for EVERY file outside protected-main's `benchmark.json`
#      `editablePaths` — covering `.github/workflows/`, `.github/scripts/`,
#      `tools/`, `setup.sh`, `Package.swift`, `Package.resolved`,
#      `benchmark.json`, `fixtures/`, `Sources/`, and `Tests/`.
#   2. Does not introduce gitlinks (160000) or symlinks (120000) inside
#      `editablePaths`.
#   3. On ANY refusal, flushes the refusal diagnostic and terminates its
#      ancestor `Runner.Worker` process via SIGKILL (leaving `Runner.Listener`
#      untouched) so tampered workflows cannot execute `if: always()`,
#      `if: failure()`, or `post:` steps after the pre-job hook fails.
#
# Unit-test-only CLI flags (never accepted via environment variables):
#   --config <path>                Override config file path (relaxes uid==0 check,
#                                  still enforces regular non-symlink file and
#                                  not group/world writable).
#   --test-submission-repo <path>  Local git repository holding GITHUB_SHA.
#   --skip-fetch                   Fail closed if GITHUB_SHA is absent locally.

set -eu

# Re-exec under a scrubbed environment before touching git or python3.
if [ "${1:-}" != "--_env-sanitized" ]; then
  ENV_BIN="/usr/bin/env"
  [ -x "${ENV_BIN}" ] || ENV_BIN="$(command -v env)"
  exec "${ENV_BIN}" -i \
    PATH="/usr/bin:/bin" \
    GITHUB_SHA="${GITHUB_SHA:-}" \
    RUNNER_TEMP="${RUNNER_TEMP:-}" \
    TMPDIR="${TMPDIR:-/tmp}" \
    /bin/sh "$0" --_env-sanitized "$@"
fi
shift

kill_ancestor_runner_worker() {
  ps_bin="/bin/ps"
  [ -x "${ps_bin}" ] || ps_bin="/usr/bin/ps"
  [ -x "${ps_bin}" ] || return 0
  kill_bin="/bin/kill"
  [ -x "${kill_bin}" ] || kill_bin="/usr/bin/kill"
  [ -x "${kill_bin}" ] || return 0
  sleep_bin="/bin/sleep"
  [ -x "${sleep_bin}" ] || sleep_bin="/usr/bin/sleep"

  my_uid="$(/usr/bin/id -u 2>/dev/null || true)"
  cur_pid="$$"
  hops=0
  while [ "${hops}" -lt 32 ]; do
    hops=$((hops + 1))
    ppid="$("${ps_bin}" -o ppid= -p "${cur_pid}" 2>/dev/null | /usr/bin/tr -d '[:space:]' || true)"
    [ -n "${ppid}" ] || break
    case "${ppid}" in
      *[!0-9]*) break ;;
    esac
    if [ "${ppid}" -le 1 ] || [ "${ppid}" -eq "${cur_pid}" ]; then
      break
    fi

    puid="$("${ps_bin}" -o uid= -p "${ppid}" 2>/dev/null | /usr/bin/tr -d '[:space:]' || true)"
    pcomm="$("${ps_bin}" -o comm= -p "${ppid}" 2>/dev/null | /usr/bin/sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true)"
    [ -n "${pcomm}" ] || break
    pbase="${pcomm##*/}"

    if [ "${pbase}" = "Runner.Listener" ]; then
      break
    fi

    matched=0
    if [ "${pbase}" = "Runner.Worker" ]; then
      matched=1
    elif [ "${pbase}" = "dotnet" ]; then
      pargs="$("${ps_bin}" -o args= -p "${ppid}" 2>/dev/null || true)"
      for tok in ${pargs}; do
        tbase="${tok##*/}"
        if [ "${tbase}" = "Runner.Listener" ] || [ "${tbase}" = "Runner.Listener.dll" ]; then
          matched=0
          break
        fi
        if [ "${tbase}" = "Runner.Worker.dll" ]; then
          matched=1
        fi
      done
    fi

    if [ "${matched}" -eq 1 ] && { [ -z "${my_uid}" ] || [ "${puid}" = "${my_uid}" ]; }; then
      printf 'runner-hook-verify-workflow-pin: terminating Runner.Worker (pid=%s) with SIGKILL\n' "${ppid}" >&2
      [ -x "${sleep_bin}" ] && "${sleep_bin}" 0.3 2>/dev/null || true
      "${kill_bin}" -9 "${ppid}" 2>/dev/null || true
      break
    fi

    cur_pid="${ppid}"
  done
}

refuse() {
  code="$1"
  reason="$2"
  shift 2
  printf 'runner-hook-verify-workflow-pin: REFUSED (%s): %s\n' "${reason}" "$*" >&2
  kill_ancestor_runner_worker
  exit "${code}"
}

PYTHON_BIN="/usr/bin/python3"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="$(command -v python3 2>/dev/null || true)"
fi
[ -n "${PYTHON_BIN}" ] && [ -x "${PYTHON_BIN}" ] || refuse 2 missing-python "python3 not found"

GIT_BIN="/usr/bin/git"
if [ ! -x "${GIT_BIN}" ]; then
  GIT_BIN="$(command -v git 2>/dev/null || true)"
fi
[ -n "${GIT_BIN}" ] && [ -x "${GIT_BIN}" ] || refuse 2 missing-git "git not found"

DEFAULT_CONFIG="/etc/mlxfast/workflow-pin.conf"
CONFIG_PATH="${DEFAULT_CONFIG}"
CUSTOM_CONFIG=0
TEST_SUBMISSION_REPO=""
SKIP_FETCH=0

while [ "$#" -gt 0 ]; do
  case "$1" in
    --config)
      [ "$#" -ge 2 ] || refuse 2 bad-args "--config requires a path"
      CONFIG_PATH="$2"
      CUSTOM_CONFIG=1
      shift 2
      ;;
    --test-submission-repo)
      [ "$#" -ge 2 ] || refuse 2 bad-args "--test-submission-repo requires a path"
      TEST_SUBMISSION_REPO="$2"
      shift 2
      ;;
    --skip-fetch)
      SKIP_FETCH=1
      shift
      ;;
    *)
      refuse 2 bad-args "unknown argument: $1"
      ;;
  esac
done

SHA="${GITHUB_SHA:-}"
case "${SHA}" in
  *[!0-9a-fA-F]*|"")
    refuse 2 bad-sha "GITHUB_SHA must be a 40-character hex commit SHA (got '${SHA}')"
    ;;
esac
if [ "${#SHA}" -ne 40 ]; then
  refuse 2 bad-sha "GITHUB_SHA must be a 40-character hex commit SHA (got '${SHA}')"
fi

# Delegate config validation, git inspection/fetch, and full non-editable tree
# comparison to isolated python3 (-I) invoking GIT_BIN by absolute path.
exec "${PYTHON_BIN}" -I - \
  "${GIT_BIN}" "${CONFIG_PATH}" "${CUSTOM_CONFIG}" "${SHA}" \
  "${TEST_SUBMISSION_REPO}" "${SKIP_FETCH}" <<'PY'
import json, os, re, shlex, shutil, signal, stat, subprocess, sys, tempfile, time

git_bin, cfg_path, custom_flag, sub_sha, test_sub_repo, skip_fetch_flag = sys.argv[1:7]
custom_config = custom_flag == "1"
skip_fetch = skip_fetch_flag == "1"

GIT_BASE = [
    git_bin,
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.autocrlf=false",
    "-c", "safe.directory=*",
]

def _find_ancestor_runner_workers():
    ps_bin = "/bin/ps" if os.path.exists("/bin/ps") else "/usr/bin/ps"
    if not os.path.exists(ps_bin):
        return []
    my_uid = os.getuid()
    cur = os.getpid()
    seen = {cur}
    workers = []
    for _ in range(32):
        proc = subprocess.run(
            [ps_bin, "-o", "ppid=", "-p", str(cur)],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            break
        ppid_str = proc.stdout.strip()
        if not ppid_str.isdigit():
            break
        ppid = int(ppid_str)
        if ppid <= 1 or ppid in seen:
            break
        seen.add(ppid)

        meta = subprocess.run(
            [ps_bin, "-o", "uid=", "-o", "comm=", "-p", str(ppid)],
            capture_output=True,
            text=True,
        )
        if meta.returncode != 0:
            break
        line = meta.stdout.strip()
        if not line:
            break
        parts = line.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            break
        puid = int(parts[0])
        pcomm = parts[1].strip()
        pbase = os.path.basename(pcomm)

        if pbase == "Runner.Listener":
            break

        matched = False
        if pbase == "Runner.Worker":
            matched = True
        elif pbase == "dotnet":
            aproc = subprocess.run(
                [ps_bin, "-o", "args=", "-p", str(ppid)],
                capture_output=True,
                text=True,
            )
            if aproc.returncode == 0:
                try:
                    toks = shlex.split(aproc.stdout.strip())
                except ValueError:
                    toks = aproc.stdout.strip().split()
                bases = {os.path.basename(t) for t in toks}
                if "Runner.Listener" in bases or "Runner.Listener.dll" in bases:
                    break
                if "Runner.Worker.dll" in bases:
                    matched = True

        if matched and puid == my_uid:
            workers.append(ppid)
        cur = ppid
    return workers

def _kill_ancestor_runner_workers():
    workers = _find_ancestor_runner_workers()
    if not workers:
        return
    for wpid in workers:
        print(
            f"runner-hook-verify-workflow-pin: terminating Runner.Worker (pid={wpid}) with SIGKILL",
            file=sys.stderr,
            flush=True,
        )
    # Brief pause so Runner.Worker flushes the REFUSED diagnostic to GitHub Actions logs before SIGKILL.
    time.sleep(0.3)
    for wpid in workers:
        try:
            os.kill(wpid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

def refuse(code, reason, msg):
    print(f"runner-hook-verify-workflow-pin: REFUSED ({reason}): {msg}", file=sys.stderr, flush=True)
    _kill_ancestor_runner_workers()
    sys.exit(code)

tmp_git_dir = None
try:
    # 1. Parse and validate config file without shell execution.
    try:
        st = os.lstat(cfg_path)
    except FileNotFoundError:
        refuse(2, "missing-config", f"workflow-pin config file does not exist: {cfg_path}")
    except OSError as exc:
        refuse(2, "bad-config", f"cannot stat config file {cfg_path}: {exc}")

    if stat.S_ISLNK(st.st_mode):
        refuse(2, "symlink-config", f"config file must not be a symlink: {cfg_path}")
    if not stat.S_ISREG(st.st_mode):
        refuse(2, "bad-config", f"config file must be a regular file: {cfg_path}")
    if (st.st_mode & 0o022) != 0:
        refuse(
            2,
            "writable-config",
            f"config file must not be group/world writable (mode {oct(stat.S_IMODE(st.st_mode))}): {cfg_path}",
        )
    if not custom_config and st.st_uid != 0:
        refuse(
            2,
            "untrusted-config-owner",
            f"production config {cfg_path} must be owned by root (uid 0), got uid {st.st_uid}",
        )

    allowed_keys = {"TRUSTED_REPO", "TRUSTED_MAIN_REF", "FETCH_REMOTE"}
    values = {}
    with open(cfg_path, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                refuse(2, "bad-config", f"{cfg_path}:{lineno}: expected KEY=VALUE")
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == '"' and val[-1] == '"') or (val[0] == "'" and val[-1] == "'")):
                val = val[1:-1]
            if key not in allowed_keys:
                refuse(2, "bad-config", f"{cfg_path}:{lineno}: unsupported config key '{key}'")
            values[key] = val

    trusted_repo = values.get("TRUSTED_REPO", "/opt/mlxfast/trusted-repo.git")
    main_ref = values.get("TRUSTED_MAIN_REF", "refs/heads/main")
    fetch_remote = values.get("FETCH_REMOTE", "origin")

    if not trusted_repo or not os.path.isabs(trusted_repo):
        refuse(2, "bad-config", f"TRUSTED_REPO must be an absolute path (got '{trusted_repo}')")
    if not re.fullmatch(r"refs/(heads|remotes)/[A-Za-z0-9._/-]+", main_ref) or ".." in main_ref:
        refuse(
            2,
            "bad-main-ref",
            f"TRUSTED_MAIN_REF must be a canonical refs/heads/* or refs/remotes/* ref (got '{main_ref}')",
        )
    if not fetch_remote or any(c in fetch_remote for c in "\t\r\n"):
        refuse(2, "bad-config", f"invalid FETCH_REMOTE '{fetch_remote}'")

    if not os.path.isdir(trusted_repo):
        refuse(2, "missing-trusted-repo", f"TRUSTED_REPO does not exist: {trusted_repo}")

    def run_git_rc(repo, *args):
        return subprocess.run(GIT_BASE + ["-C", repo, *args], capture_output=True)

    def run_git(repo, *args):
        proc = run_git_rc(repo, *args)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            refuse(2, "git-error", f"git {' '.join(args)} in {repo} failed: {err}")
        return proc.stdout

    if run_git_rc(trusted_repo, "rev-parse", "--git-dir").returncode != 0:
        refuse(2, "invalid-trusted-repo", f"TRUSTED_REPO is not a git repository: {trusted_repo}")

    rev_proc = run_git_rc(trusted_repo, "rev-parse", "--verify", "--quiet", f"{main_ref}^{{commit}}")
    trusted_sha = rev_proc.stdout.decode("ascii", errors="replace").strip()
    if rev_proc.returncode != 0 or not re.fullmatch(r"[0-9a-fA-F]{40}", trusted_sha):
        refuse(2, "missing-main-ref", f"cannot resolve {main_ref} to a commit in {trusted_repo}")

    # 2. Locate or safely fetch GITHUB_SHA without mutating the trusted repo.
    if test_sub_repo:
        if run_git_rc(test_sub_repo, "rev-parse", "--verify", "--quiet", f"{sub_sha}^{{commit}}").returncode != 0:
            refuse(2, "missing-submission-sha", f"GITHUB_SHA {sub_sha} not found in --test-submission-repo={test_sub_repo}")
        sub_repo = test_sub_repo
    elif run_git_rc(trusted_repo, "rev-parse", "--verify", "--quiet", f"{sub_sha}^{{commit}}").returncode == 0:
        sub_repo = trusted_repo
    else:
        if skip_fetch:
            refuse(2, "missing-submission-sha", f"GITHUB_SHA {sub_sha} not present locally and --skip-fetch was passed")
        url_proc = run_git_rc(trusted_repo, "remote", "get-url", fetch_remote)
        remote_url = url_proc.stdout.decode("utf-8", errors="replace").strip() if url_proc.returncode == 0 else fetch_remote
        tmp_git_dir = tempfile.mkdtemp(prefix="runner-hook-pin.", dir=os.environ.get("TMPDIR") or "/tmp")
        run_git(tmp_git_dir, "init", "--bare", "--quiet")
        fetch_proc = run_git_rc(tmp_git_dir, "fetch", "--quiet", "--depth=1", "--no-tags", remote_url, sub_sha)
        if fetch_proc.returncode != 0:
            refuse(2, "fetch-failed", f"failed to fetch GITHUB_SHA {sub_sha} from {remote_url}")
        sub_repo = tmp_git_dir

    def load_tree(repo, commit):
        raw = run_git(repo, "ls-tree", "-r", "-z", "--full-tree", commit)
        entries = {}
        for rec in raw.split(b"\0"):
            if not rec:
                continue
            meta, path_bytes = rec.split(b"\t", 1)
            mode, kind, sha = meta.decode("ascii").split(" ", 2)
            path = path_bytes.decode("utf-8", errors="surrogateescape")
            entries[path] = (mode, kind, sha)
        return entries

    trusted_tree = load_tree(trusted_repo, trusted_sha)
    if ".github/workflows/benchmark.yml" not in trusted_tree:
        refuse(2, "missing-benchmark-yml", f"protected main ({trusted_sha}) is missing .github/workflows/benchmark.yml")
    if "benchmark.json" not in trusted_tree:
        refuse(2, "missing-benchmark-json", f"protected main ({trusted_sha}) is missing benchmark.json")

    try:
        manifest = json.loads(run_git(trusted_repo, "show", f"{trusted_sha}:benchmark.json").decode("utf-8"))
    except Exception as exc:
        refuse(2, "bad-benchmark-json", f"cannot parse protected main benchmark.json: {exc}")

    editable_paths = manifest.get("editablePaths")
    if not isinstance(editable_paths, list) or not editable_paths or not all(isinstance(p, str) and p for p in editable_paths):
        refuse(2, "bad-editable-paths", "protected main benchmark.json has missing or malformed editablePaths")

    FORBIDDEN_NON_EDITABLE_PREFIXES = (
        ".github",
        "tools",
        "setup.sh",
        "package.swift",
        "package.resolved",
        "benchmark.json",
        "fixtures",
        "benchd",
        "benchd-bin",
        ".gitmodules",
    )

    norm_editable = []
    for raw_p in editable_paths:
        p = raw_p.strip("/")
        if not p or raw_p.startswith("/") or "\\" in raw_p or "/../" in f"/{p}/" or "/./" in f"/{p}/":
            refuse(2, "bad-editable-paths", f"unsafe editablePath '{raw_p}' in protected main benchmark.json")
        low = p.lower()
        for forb in FORBIDDEN_NON_EDITABLE_PREFIXES:
            if low == forb or low.startswith(forb + "/") or forb.startswith(low + "/"):
                refuse(2, "forbidden-editable-path", f"protected main editablePath '{raw_p}' overlaps protected surface '{forb}'")
        norm_editable.append(low)

    def is_editable(path):
        low = path.lower()
        for prefix in norm_editable:
            if low == prefix or low.startswith(prefix + "/"):
                return True
        return False

    sub_tree = load_tree(sub_repo, sub_sha)

    trusted_pinned = {p: v for p, v in trusted_tree.items() if not is_editable(p)}
    sub_pinned = {p: v for p, v in sub_tree.items() if not is_editable(p)}

    mismatches = []
    for path in sorted(set(trusted_pinned) | set(sub_pinned)):
        t_val = trusted_pinned.get(path)
        s_val = sub_pinned.get(path)
        if t_val != s_val:
            if t_val is None:
                mismatches.append(f"added {path} ({s_val[0]} {s_val[1]} {s_val[2][:12]})")
            elif s_val is None:
                mismatches.append(f"deleted {path} (expected {t_val[0]} {t_val[1]} {t_val[2][:12]})")
            else:
                mismatches.append(
                    f"modified {path}: expected {t_val[0]} {t_val[1]} {t_val[2][:12]}, "
                    f"got {s_val[0]} {s_val[1]} {s_val[2][:12]}"
                )

    if mismatches:
        sample = "; ".join(mismatches[:10])
        extra = f" (+{len(mismatches) - 10} more)" if len(mismatches) > 10 else ""
        refuse(
            1,
            "workflow-pin-mismatch",
            f"{len(mismatches)} non-editable path(s) at {sub_sha[:12]} differ from protected {main_ref} ({trusted_sha[:12]}): {sample}{extra}",
        )

    for path, (mode, kind, sha) in sorted(sub_tree.items()):
        if is_editable(path) and mode in ("120000", "160000"):
            refuse(
                1,
                "forbidden-editable-entry",
                f"dispatched commit {sub_sha[:12]} introduces disallowed git mode {mode} ({kind}) at editable path '{path}'",
            )

    print(
        f"runner-hook-verify-workflow-pin: OK ({sub_sha[:12]} matches {main_ref} "
        f"{trusted_sha[:12]} across all {len(trusted_pinned)} non-editable paths)"
    )
except SystemExit:
    raise
except Exception as exc:
    refuse(2, "internal-verifier-error", f"unexpected verifier exception: {exc}")
finally:
    if tmp_git_dir and os.path.isdir(tmp_git_dir):
        shutil.rmtree(tmp_git_dir, ignore_errors=True)
PY
