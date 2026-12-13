#!/usr/bin/env python3
"""Write the Seatbelt profile that confines participant code on the ranked box.

This is the one source of the profile rules. Three trusted callers use it:

  tools/sandboxed-cli.sh         the transform and the other CLI verbs
  tools/resident-up.sh           the resident bench-worker
  tools/sandboxed-build.sh       the compile steps of the build (--build)

The profile prints on stdout. The rules (Seatbelt last-match-wins):

  * deny all network, except the Unix sockets that --unix-socket names;
  * deny process-fork, and deny process-exec except the paths --exec names
    (sandbox-exec itself execs the first program after it applies the
    profile, so that program must be named). With --build, fork and exec are
    allowed, because a build starts compilers and linkers;
  * deny the DNS resolver mach services;
  * deny every file write, then allow writes to the device nodes, to every
    --write-subpath tree, to every path that starts with a --write-prefix, and
    to every --unix-socket path;
  * deny sibling reads across the challenge workspace parent directory
    (parent of --tree and of evaluator roots when not a system root or $HOME),
    RESIDENT_UP_LOG_ROOT, and (for non-build workers/CLI) foreign /private/tmp
    trees, then explicitly re-allow reads ONLY for --tree, --read-subpath,
    --exec literals, --write-subpath, --write-prefix, and --unix-socket
    (plus metadata traversal on their ancestors);
  * last, so that they win over every allow above: deny every read and write
    of the evaluator-only paths that the environment names AND user credential
    paths (~/.ssh, ~/.aws, ~/.gnupg, ~/.config/gh, ~/.netrc, ~/.git-credentials).

The evaluator-only paths come from the environment, not from arguments, so
that every caller denies the same set: MLXFAST_QWEN38_GOLDEN_DIR (the fleet
and benchd 3101418f golden-dir env contract), MLXFAST_CORRECTNESS_GOLDEN_PATH,
MLXFAST_PRIVATE_DIR, MLXFAST_BASELINE_WORKSPACE, MLXFAST_BASELINE_CALIBRATION,
BENCHD_BIN_DIR, the build cache root (MLXFAST_BUILD_CACHE_DIR, else
~/.cache/mlxfast-engine-build), and the runner registration files two levels
above RUNNER_WORKSPACE. The reference workspace is not denied when --tree is
inside it, because then the confined program is that workspace's own.

With --official, the four paths that an official run must name
(MLXFAST_QWEN38_GOLDEN_DIR, MLXFAST_BASELINE_WORKSPACE,
MLXFAST_BASELINE_CALIBRATION, BENCHD_BIN_DIR) plus RUNNER_WORKSPACE are
required. The script exits 2 and names the unset ones when one is missing,
because the deny list would otherwise be incomplete.

Seatbelt matches resolved paths. Each path is resolved at its deepest existing
ancestor (/tmp becomes /private/tmp) and the rest is kept, because an output
tree may not exist yet.
"""

import argparse
import os
import sys

# Note: MLXFAST_QWEN38_GOLDEN_DIR is the fleet/benchd 3101418f env contract
# read directly by the compiled benchd binary; do not rename without a
# coordinated benchd + fleet runner rollout.
OFFICIAL_REQUIRED = (
    "MLXFAST_QWEN38_GOLDEN_DIR",
    "MLXFAST_BASELINE_WORKSPACE",
    "MLXFAST_BASELINE_CALIBRATION",
    "BENCHD_BIN_DIR",
)
OTHER_EVALUATOR_PATHS = (
    "MLXFAST_CORRECTNESS_GOLDEN_PATH",
    "MLXFAST_PRIVATE_DIR",
)
RUNNER_REGISTRATION_FILES = (".credentials", ".credentials_rsaparams", ".runner")
SENSITIVE_HOME_SUBPATHS = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".config",
    ".config/gh",
    ".config/mlxfast-dev",
    ".config/yukon",
    ".config/darkbloom",
)
SENSITIVE_HOME_LITERALS = (".netrc", ".git-credentials")
BUILD_HOME_READ_ALLOW_REL = (
    "Library/Developer",
    "Library/Caches/org.swift.swiftpm",
    "Library/Caches/com.apple.metal",
    "Library/Caches/com.apple.metalfe",
    ".swiftpm",
)
SHARED_ROOT = "/Users/Shared"
SYSTEM_ROOTS = {
    "/",
    "/Users",
    "/tmp",
    "/private",
    "/private/tmp",
    "/var",
    "/private/var",
    "/Volumes",
    "/opt",
    "/usr",
    "/Library",
    "/System",
}


def resolved(path):
    path = os.path.abspath(path)
    rest = []
    while not os.path.lexists(path) and path != "/":
        path, tail = os.path.split(path)
        rest.insert(0, tail)
    return os.path.join(os.path.realpath(path), *rest)


def resolved_prefix(prefix):
    # A prefix ends in a partial file name, so only its directory is resolved.
    directory, partial = os.path.split(os.path.abspath(prefix))
    return os.path.join(resolved(directory), partial)


def quoted(path):
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def regex_escaped(value):
    special = "\\^$.|?*+()[]{}\""
    return "".join("\\" + c if c in special else c for c in value)


def inside(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def is_safe_workspace_parent(parent, home_resolved):
    if not parent or parent in SYSTEM_ROOTS:
        return False
    if home_resolved and parent == home_resolved:
        return False
    return True


def workspace_isolation_roots(env, tree, build_mode):
    """Home, /Users/Shared, challenge workspace parents, and temp roots denied by default."""
    home = env.get("HOME") or os.path.expanduser("~")
    home_resolved = resolved(home) if home else ""
    baseline = env.get("MLXFAST_BASELINE_WORKSPACE", "")
    baseline_r = resolved(baseline) if baseline else ""
    tree_r = resolved(tree) if tree else ""
    tree_in_baseline = bool(baseline_r and tree_r and inside(tree_r, baseline_r))

    roots = []
    if home_resolved and home_resolved not in SYSTEM_ROOTS:
        roots.append(home_resolved)
    shared_r = resolved(SHARED_ROOT)
    if shared_r and shared_r not in roots:
        roots.append(shared_r)

    candidates = []
    if tree_r:
        parent = os.path.dirname(baseline_r) if tree_in_baseline else os.path.dirname(tree_r)
        candidates.append(parent)
    for var in ("MLXFAST_QWEN38_GOLDEN_DIR", "MLXFAST_BASELINE_WORKSPACE", "MLXFAST_BASELINE_CALIBRATION"):
        val = env.get(var, "")
        if val:
            candidates.append(os.path.dirname(resolved(val)))
    log_root = env.get("RESIDENT_UP_LOG_ROOT", "")
    if log_root:
        lr = resolved(log_root)
        if lr not in roots:
            roots.append(lr)
    for parent in candidates:
        if is_safe_workspace_parent(parent, home_resolved) and parent not in roots:
            roots.append(parent)
    if not build_mode and "/private/tmp" not in roots:
        roots.append("/private/tmp")
    return roots


def home_developer_app_read(env):
    """If Xcode / Developer tools live inside $HOME (e.g. ~/Applications/Xcode.app),
    return that .app bundle path so dyld/toolchains inside it remain readable when
    $HOME is denied by default."""
    home = env.get("HOME") or os.path.expanduser("~")
    if not home:
        return []
    home_r = resolved(home)
    dev_dir = env.get("DEVELOPER_DIR", "")
    if not dev_dir:
        try:
            import subprocess
            dev_dir = subprocess.check_output(
                ["/usr/bin/xcode-select", "-p"], stderr=subprocess.DEVNULL, text=True
            ).strip()
        except Exception:
            dev_dir = ""
    if not dev_dir:
        return []
    dev_r = resolved(dev_dir)
    if not inside(dev_r, home_r):
        return []
    cur = dev_r
    while cur != home_r and cur != "/":
        if cur.endswith(".app"):
            return [cur]
        cur = os.path.dirname(cur)
    return [dev_r]


def build_home_toolchain_reads(env):
    """Explicit toolchain/cache dirs inside $HOME needed by --build compiles."""
    home = env.get("HOME") or os.path.expanduser("~")
    if not home:
        return []
    home_r = resolved(home)
    allow = []
    for rel in BUILD_HOME_READ_ALLOW_REL:
        cand = os.path.join(home_r, rel)
        if os.path.exists(cand):
            allow.append(resolved(cand))
    for path in home_developer_app_read(env):
        if path not in allow:
            allow.append(path)
    return allow


def metadata_ancestors(paths, denied_roots):
    """Ancestors strictly inside a denied root that need metadata traversal."""
    ancestors = set()
    for p in paths:
        cur = os.path.dirname(p)
        while cur and cur != "/":
            if any(inside(cur, dr) for dr in denied_roots):
                ancestors.add(cur)
            cur = os.path.dirname(cur)
    for dr in denied_roots:
        ancestors.add(dr)
    return sorted(ancestors)


def evaluator_paths(env, tree):
    paths = [env.get(name, "") for name in OFFICIAL_REQUIRED + OTHER_EVALUATOR_PATHS]
    home = env.get("HOME") or os.path.expanduser("~")
    paths.append(env.get("MLXFAST_BUILD_CACHE_DIR") or os.path.join(home, ".cache/mlxfast-engine-build"))
    baseline = env.get("MLXFAST_BASELINE_WORKSPACE", "")
    if baseline and tree and inside(resolved(tree), resolved(baseline)):
        paths.remove(baseline)
    runner_workspace = env.get("RUNNER_WORKSPACE", "")
    if runner_workspace:
        runner_root = os.path.dirname(os.path.dirname(os.path.abspath(runner_workspace)))
        paths += [os.path.join(runner_root, name) for name in RUNNER_REGISTRATION_FILES]
    return [resolved(path) for path in paths if path]


def sensitive_home_paths(env):
    home = env.get("HOME") or os.path.expanduser("~")
    if not home:
        return [], []
    home_r = resolved(home)
    subpaths = [os.path.join(home_r, rel) for rel in SENSITIVE_HOME_SUBPATHS]
    literals = [os.path.join(home_r, rel) for rel in SENSITIVE_HOME_LITERALS]
    return subpaths, literals


def main():
    parser = argparse.ArgumentParser(description="Print the ranked-box Seatbelt profile.")
    parser.add_argument("--exec", dest="execs", action="append", default=[],
                        help="a program the confined process may exec (repeat)")
    parser.add_argument("--build", action="store_true",
                        help="allow fork and every exec, for a build")
    parser.add_argument("--read-subpath", action="append", default=[],
                        help="an explicit tree or file the confined process may read (repeat)")
    parser.add_argument("--write-subpath", action="append", default=[],
                        help="a tree the confined process may write (repeat)")
    parser.add_argument("--write-prefix", action="append", default=[],
                        help="a path prefix the confined process may write (repeat)")
    parser.add_argument("--unix-socket", action="append", default=[],
                        help="a Unix socket the confined process may bind and use (repeat)")
    parser.add_argument("--tree", default="",
                        help="the checkout the confined program comes from")
    parser.add_argument("--official", action="store_true",
                        help="require the evaluator paths that an official run must name")
    args = parser.parse_args()
    if not args.build and not args.execs:
        parser.error("--exec is required without --build")

    env = os.environ
    if args.official:
        # RUNNER_WORKSPACE gives the path of the runner registration files.
        missing = [name for name in OFFICIAL_REQUIRED + ("RUNNER_WORKSPACE",) if not env.get(name)]
        if missing:
            sys.stderr.write(
                "seatbelt-profile.py: an official run needs the runner environment to name "
                "the evaluator-only paths the profile denies; unset: %s\n" % ", ".join(missing))
            return 2

    lines = ["(version 1)", "(allow default)", "(deny network*)"]
    sockets = []
    for sock in args.unix_socket:
        for path in sorted({os.path.abspath(sock), resolved(sock)}):
            if path not in sockets:
                sockets.append(path)
    for sock in sockets:
        lines.append("(allow network-bind network-inbound network-outbound (local unix-socket (path-literal %s)))" % quoted(sock))
        lines.append("(allow network-outbound (remote unix-socket (path-literal %s)))" % quoted(sock))
    if not args.build:
        lines += ["(deny process-fork)", "(deny process-exec*)"]
        for program in args.execs:
            lines.append("(allow process-exec (literal %s))" % quoted(resolved(program)))
    lines += [
        '(deny mach-lookup (global-name "com.apple.mDNSResponder"))',
        '(deny mach-lookup (global-name "com.apple.system.mDNSResponder"))',
        '(deny mach-lookup (global-name-prefix "com.apple.mDNSResponder"))',
        "(deny file-write*)",
        '(allow file-write* (literal "/dev/null") (literal "/dev/zero") (literal "/dev/dtracehelper"))',
    ]

    # Workspace & temp read isolation: deny sibling files in the challenge
    # workspace parent, RESIDENT_UP_LOG_ROOT, and (for non-build) foreign
    # /private/tmp trees, then re-allow ONLY the explicitly scoped trees below.
    denied_roots = workspace_isolation_roots(env, args.tree, args.build)

    resolved_reads = []
    if args.tree:
        resolved_reads.append(resolved(args.tree))
    for path in args.read_subpath:
        rp = resolved(path)
        if rp not in resolved_reads:
            resolved_reads.append(rp)
    for path in home_developer_app_read(env):
        if path not in resolved_reads:
            resolved_reads.append(path)
    if args.build:
        for path in build_home_toolchain_reads(env):
            if path not in resolved_reads:
                resolved_reads.append(path)
    resolved_writes = [resolved(path) for path in args.write_subpath]
    resolved_execs = [resolved(program) for program in args.execs]
    prefix_dirs = [os.path.dirname(resolved_prefix(prefix)) for prefix in args.write_prefix]

    # Broad write subpaths (e.g. DARWIN_USER_TEMP_DIR in --build) that contain
    # a denied_root must be allowed BEFORE denied_roots so they cannot re-open
    # sibling files inside the challenge workspace root.
    broad_writes = [
        p for p in resolved_writes
        if any(inside(dr, p) and dr != p for dr in denied_roots)
    ]
    scoped_writes = [p for p in resolved_writes if p not in broad_writes]

    for path in broad_writes:
        lines.append("(allow file-read* (subpath %s))" % quoted(path))
        lines.append("(allow file-write* (subpath %s))" % quoted(path))

    for root in denied_roots:
        lines.append("(deny file-read* file-write* (subpath %s))" % quoted(root))

    for anc in metadata_ancestors(
        resolved_reads + scoped_writes + resolved_execs + sockets + prefix_dirs,
        denied_roots,
    ):
        lines.append("(allow file-read-metadata (literal %s))" % quoted(anc))

    for path in resolved_reads:
        lines.append("(allow file-read* (subpath %s))" % quoted(path))
    for program in resolved_execs:
        lines.append("(allow file-read* (literal %s))" % quoted(program))
    for path in scoped_writes:
        lines.append("(allow file-read* (subpath %s))" % quoted(path))
        lines.append("(allow file-write* (subpath %s))" % quoted(path))
    for prefix in args.write_prefix:
        rp = regex_escaped(resolved_prefix(prefix))
        lines.append("(allow file-read* (regex #\"^%s\"))" % rp)
        lines.append("(allow file-write* (regex #\"^%s\"))" % rp)
    for sock in sockets:
        lines.append("(allow file-read* (literal %s))" % quoted(sock))
        lines.append("(allow file-write* (literal %s))" % quoted(sock))

    # Last, so that these rules win over every allow above (including any
    # re-allowed read/write paths or --tree).
    cred_subpaths, cred_literals = sensitive_home_paths(env)
    for path in cred_subpaths:
        lines.append("(deny file-read* file-write* (subpath %s))" % quoted(path))
    for path in cred_literals:
        lines.append("(deny file-read* file-write* (literal %s))" % quoted(path))
    for path in evaluator_paths(env, args.tree):
        lines.append("(deny file-read* file-write* (subpath %s))" % quoted(path))
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
