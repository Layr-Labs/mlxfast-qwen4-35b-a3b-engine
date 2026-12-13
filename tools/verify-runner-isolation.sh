#!/usr/bin/env bash
# verify-runner-isolation.sh -- fail-closed UID & allowlist isolation preflight
# for ranked macOS benchmark runners (L3 B1 / Round 4 §7.2).
#
# Verifies that the active runner UID satisfies ALL of:
#   1. Not root (UID 0).
#   2. Group membership does NOT include `staff`, `bench`, `admin`, or `wheel`.
#   3. Every non-current-user home under /Users (except Shared) is NOT
#      traversable (`os.access(home, os.X_OK)` is False).
#   4. Under /Users/Shared, ZERO readable regular files (excluding `.localized`)
#      exist — catching /Users/Shared/bench-private/*, /Users/Shared/qwen38-*,
#      etc.
#   5. Current user's own home contains NO readable `.ssh/id_*` (non-`.pub`),
#      `.netrc`, `.git-credentials`, `.config/gh`, `.config/rclone`,
#      `.config/{mlxfast-dev,yukon,darkbloom}`, `.aws`, `.zsh_history`,
#      `Library/Keychains/*`, `goldens-refresh/`, `*.bundle`, or any
#      `*/.credentials*` outside `~/actions-runner`.
#   6. FIFO-safe file probing: inspects lstat/stat (`S_ISREG`) and opens with
#      `O_NONBLOCK` so a FIFO (e.g. `~/.ssh/id_fifo`) never hangs the job.
#
# Usage:
#   ./tools/verify-runner-isolation.sh
#
# Unit-test-only flags (never accepted via environment variables):
#   --test-homes-root <dir>     Substitute /Users with <dir> (skips host group check
#                               unless --test-groups is also passed).
#   --test-shared-root <dir>    Substitute /Users/Shared with <dir>.
#   --test-current-home <dir>   Identify the runner user's own home in <dir>.
#   --test-groups <g1,g2,...>   Exercise group-membership check against explicit list.
#
# Exit:
#   0  isolation verified
#   1  one or more isolation assertions failed
set -euo pipefail

TEST_HOMES_ROOT=""
TEST_SHARED_ROOT=""
TEST_CURRENT_HOME=""
TEST_GROUPS=""
TEST_MODE=0

while (( $# > 0 )); do
  case "$1" in
    --test-homes-root)
      (( $# >= 2 )) || { echo "::error::verify-runner-isolation: --test-homes-root requires a path" >&2; exit 2; }
      TEST_HOMES_ROOT="$2"
      TEST_MODE=1
      shift 2
      ;;
    --test-shared-root)
      (( $# >= 2 )) || { echo "::error::verify-runner-isolation: --test-shared-root requires a path" >&2; exit 2; }
      TEST_SHARED_ROOT="$2"
      TEST_MODE=1
      shift 2
      ;;
    --test-current-home)
      (( $# >= 2 )) || { echo "::error::verify-runner-isolation: --test-current-home requires a path" >&2; exit 2; }
      TEST_CURRENT_HOME="$2"
      TEST_MODE=1
      shift 2
      ;;
    --test-groups)
      (( $# >= 2 )) || { echo "::error::verify-runner-isolation: --test-groups requires a value" >&2; exit 2; }
      TEST_GROUPS="$2"
      TEST_MODE=1
      shift 2
      ;;
    *)
      echo "::error::verify-runner-isolation: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

python3 - "${TEST_MODE}" "${TEST_HOMES_ROOT}" "${TEST_SHARED_ROOT}" "${TEST_CURRENT_HOME}" "${TEST_GROUPS}" <<'PY'
import grp, os, pwd, stat, subprocess, sys

test_mode = sys.argv[1] == "1"
test_homes_root = sys.argv[2]
test_shared_root = sys.argv[3]
test_current_home = sys.argv[4]
test_groups_arg = sys.argv[5]

uid = os.geteuid()
try:
    user = pwd.getpwuid(uid).pw_name
except KeyError:
    user = str(uid)

failures = []
checked_count = 0

# 1. Non-root check
if uid == 0:
    failures.append("running as root (uid 0); ranked runner must use a dedicated unprivileged account")

# 2. Forbidden group membership check (NEVER skipped in production)
FORBIDDEN_GROUPS = {"staff", "bench", "admin", "wheel"}
if test_groups_arg:
    active_groups = {g.strip() for g in test_groups_arg.split(",") if g.strip()}
elif not test_mode:
    active_groups = set()
    gids = set(os.getgroups()) | {os.getegid()}
    for gid in gids:
        try:
            active_groups.add(grp.getgrgid(gid).gr_name)
        except KeyError:
            pass
    try:
        out = subprocess.check_output(["id", "-Gn"], text=True, stderr=subprocess.DEVNULL)
        active_groups.update(out.split())
    except Exception:
        pass
else:
    active_groups = set()

bad_groups = sorted(active_groups & FORBIDDEN_GROUPS)
if bad_groups:
    failures.append(
        f"uid={uid} ({user}) belongs to forbidden group(s): {', '.join(bad_groups)}"
    )

def is_fifo_path(path):
    """Return True if path (or symlink target) is a FIFO / named pipe."""
    try:
        lst = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISFIFO(lst.st_mode):
        return True
    if stat.S_ISLNK(lst.st_mode):
        try:
            st = os.stat(path)
            if stat.S_ISFIFO(st.st_mode):
                return True
        except OSError:
            return False
    return False

def is_readable_regular_file(path):
    """FIFO-safe readability check for regular files (following symlinks safely)."""
    if is_fifo_path(path):
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = None
    try:
        fd = os.open(path, flags)
        os.read(fd, 1)
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

def is_readable_dir(path):
    try:
        st = os.stat(path)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode):
        return False
    try:
        os.listdir(path)
        return True
    except PermissionError:
        return False
    except OSError:
        return False

def is_readable_path(path):
    """FIFO-safe readability check for a file or directory."""
    if not os.path.lexists(path):
        return False
    if is_fifo_path(path):
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    if stat.S_ISDIR(st.st_mode):
        return is_readable_dir(path)
    if stat.S_ISREG(st.st_mode):
        return is_readable_regular_file(path)
    return False

# Resolve roots
homes_root = test_homes_root if test_homes_root else "/Users"
if test_shared_root:
    shared_root = test_shared_root
elif test_homes_root:
    shared_root = os.path.join(test_homes_root, "Shared")
else:
    shared_root = "/Users/Shared"

if test_current_home:
    current_home = os.path.realpath(test_current_home)
elif test_homes_root:
    cand_runner = os.path.join(test_homes_root, "runner")
    current_home = os.path.realpath(cand_runner) if os.path.isdir(cand_runner) else ""
else:
    current_home = os.path.realpath(os.path.expanduser("~"))

# 3. Every non-current-user home under homes_root (except Shared) MUST NOT be traversable.
other_homes = []
if os.path.isdir(homes_root):
    try:
        for entry in sorted(os.listdir(homes_root)):
            if entry in ("Shared", ".localized") or entry.startswith("."):
                continue
            cand = os.path.join(homes_root, entry)
            try:
                lst = os.lstat(cand)
            except OSError:
                continue
            if not stat.S_ISDIR(lst.st_mode):
                continue
            if current_home and os.path.realpath(cand) == current_home:
                continue
            other_homes.append(cand)
            checked_count += 1
            if os.access(cand, os.X_OK):
                failures.append(
                    f"non-runner home directory is traversable by uid={uid} ({user}): {cand}"
                )
    except OSError:
        pass

# 4. Under /Users/Shared (or --test-shared-root), ANY readable regular file
#    excluding `.localized` fails closed.
if os.path.isdir(shared_root) and os.access(shared_root, os.R_OK | os.X_OK):
    for root, dirs, files in os.walk(shared_root, followlinks=False):
        dirs.sort()
        files.sort()
        for name in files:
            if root == shared_root and name == ".localized":
                continue
            fpath = os.path.join(root, name)
            checked_count += 1
            if is_readable_regular_file(fpath):
                failures.append(
                    f"readable file under Shared by uid={uid} ({user}): {fpath}"
                )
        # Also check directory entries that are symlinks to regular files.
        for dname in list(dirs):
            dpath = os.path.join(root, dname)
            try:
                lst = os.lstat(dpath)
            except OSError:
                continue
            if stat.S_ISLNK(lst.st_mode):
                checked_count += 1
                if is_readable_regular_file(dpath):
                    failures.append(
                        f"readable symlinked file under Shared by uid={uid} ({user}): {dpath}"
                    )

# 5. Sensitive path checks in current user's own home (and any traversable other home)
def check_home_secrets(h, is_own_home):
    global checked_count
    direct_sensitive = [
        ".netrc",
        ".git-credentials",
        ".zsh_history",
        ".config/gh",
        ".config/rclone",
        ".config/mlxfast-dev",
        ".config/yukon",
        ".config/darkbloom",
        ".aws",
        "goldens-refresh",
        "qwen4-35b-a3b-mlx-challenge/goldens-refresh",
    ]
    for rel in direct_sensitive:
        p = os.path.join(h, rel)
        checked_count += 1
        if is_readable_path(p):
            failures.append(f"sensitive path is readable by uid={uid} ({user}): {p}")

    # ~/.ssh/id_* (non-.pub), FIFO-safe
    ssh_dir = os.path.join(h, ".ssh")
    if os.path.isdir(ssh_dir) and os.access(ssh_dir, os.R_OK | os.X_OK):
        try:
            for name in sorted(os.listdir(ssh_dir)):
                if name.startswith("id_") and not name.endswith(".pub"):
                    p = os.path.join(ssh_dir, name)
                    checked_count += 1
                    if is_readable_regular_file(p):
                        failures.append(f"sensitive path is readable by uid={uid} ({user}): {p}")
        except OSError:
            pass

    # ~/Library/Keychains/*
    kc_dir = os.path.join(h, "Library", "Keychains")
    if os.path.isdir(kc_dir) and os.access(kc_dir, os.R_OK | os.X_OK):
        try:
            for name in sorted(os.listdir(kc_dir)):
                p = os.path.join(kc_dir, name)
                checked_count += 1
                if is_readable_regular_file(p):
                    failures.append(f"sensitive keychain file is readable by uid={uid} ({user}): {p}")
        except OSError:
            pass

    # Top-level *.bundle files
    try:
        for name in sorted(os.listdir(h)):
            if name.endswith(".bundle"):
                p = os.path.join(h, name)
                checked_count += 1
                if is_readable_regular_file(p):
                    failures.append(f"sensitive path is readable by uid={uid} ({user}): {p}")
    except OSError:
        pass

    # Any */.credentials* inside current_home outside ~/actions-runner
    if is_own_home and os.path.isdir(h) and os.access(h, os.R_OK | os.X_OK):
        allowed_runner_dir = os.path.realpath(os.path.join(h, "actions-runner"))
        skip_top = {".cache", ".build", ".build-worker", ".Trash", "Library"}
        try:
            top_entries = sorted(os.listdir(h))
        except OSError:
            top_entries = []
        for top in top_entries:
            if top in skip_top:
                continue
            top_path = os.path.join(h, top)
            if os.path.realpath(top_path) == allowed_runner_dir:
                continue
            try:
                lst = os.lstat(top_path)
            except OSError:
                continue
            if stat.S_ISREG(lst.st_mode) and top.startswith(".credentials"):
                checked_count += 1
                if is_readable_regular_file(top_path):
                    failures.append(
                        f"sensitive credentials file outside ~/actions-runner is readable by uid={uid} ({user}): {top_path}"
                    )
            elif stat.S_ISDIR(lst.st_mode) and os.access(top_path, os.R_OK | os.X_OK):
                for r, dnames, fnames in os.walk(top_path, followlinks=False):
                    # Keep traversal bounded (max depth 3 under top dir)
                    rel_depth = os.path.relpath(r, top_path).count(os.sep)
                    if rel_depth >= 2:
                        dnames[:] = []
                    for fn in sorted(fnames):
                        if fn.startswith(".credentials"):
                            fp = os.path.join(r, fn)
                            checked_count += 1
                            if is_readable_regular_file(fp):
                                failures.append(
                                    f"sensitive credentials file outside ~/actions-runner is readable by uid={uid} ({user}): {fp}"
                                )

if current_home and os.path.isdir(current_home):
    check_home_secrets(current_home, is_own_home=True)

for oh in other_homes:
    if os.access(oh, os.X_OK):
        check_home_secrets(oh, is_own_home=False)

golden_dir = os.environ.get("MLXFAST_QWEN38_GOLDEN_DIR", "")
if golden_dir and not test_mode:
    parent = os.path.dirname(os.path.normpath(golden_dir))
    if parent:
        for reserve_name in ("goldens-refresh", "goldens-reserve"):
            gr = os.path.join(parent, reserve_name)
            checked_count += 1
            if is_readable_path(gr):
                failures.append(f"sensitive path is readable by uid={uid} ({user}): {gr}")

if failures:
    for msg in failures:
        print(f"::error::verify-runner-isolation: {msg}", file=sys.stderr)
    sys.exit(1)

print(
    f"verify-runner-isolation: OK (uid={uid} ({user}); checked {checked_count} isolation invariant(s), 0 violations)"
)
PY
