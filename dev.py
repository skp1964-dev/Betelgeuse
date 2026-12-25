#!/usr/bin/env python3
"""Betelgeuse developer lifecycle orchestration. Standard library only.

Subcommands cover the normal local workflow: doctor, configure, build, test,
serve/run, package, clean, status, and upstream tracking/rebase automation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
DEFAULT_BUILD_DIR = "build"
DEFAULT_RELEASE_DIR = "release"
DEFAULT_UPSTREAM_REMOTE = "upstream"
DEFAULT_UPSTREAM_BRANCH = "main"
DEFAULT_UPSTREAM_URL = "https://github.com/Betelgeuse-AI/Betelgeuse.git"
DEFAULT_TARGETS = (
    "bel-server",
    "bel-cli",
    "bel-monitor",
    "llama-ink2",
    "llama-bench",
    "test-arg-parser",
    "test-ink2-ngram",
)
TARGET_OUTPUTS = {
    "bel-server": "bel-server",
    "bel-cli": "bel-cli",
    "bel-monitor": "bel-monitor",
    "llama-ink2": "bel-inkling2",
    "llama-bench": "llama-bench",
    "test-arg-parser": "test-arg-parser",
    "test-ink2-ngram": "test-ink2-ngram",
}
BASINKV_COMMIT = "b57cbb9e32d259c71356d2ab4ae47db08f2a8854"
BASINKV_URL = "https://github.com/zellige-ai/basinkv.git"
SMOKE_MODEL_URL = (
    "https://huggingface.co/ggml-org/models-moved/resolve/main/"
    "tinyllamas/stories260K.gguf"
)
SYSTEMD_SERVICE = "betelgeuse-upstream-rebase.service"
SYSTEMD_TIMER = "betelgeuse-upstream-rebase.timer"


class DevError(RuntimeError):
    pass


def color(text: str, code: str, stream=None) -> str:
    stream = stream or sys.stdout
    if not stream.isatty() or os.environ.get("NO_COLOR"):
        return text
    return f"\033[{code}m{text}\033[0m"


def info(message: str) -> None:
    print(color("==>", "1;36") + " " + message, flush=True)


def ok(message: str) -> None:
    print(color("ok:", "1;32") + " " + message, flush=True)


def warn(message: str) -> None:
    print(color("warning:", "1;33") + " " + message, flush=True)


def fail(message: str) -> None:
    print(color("error:", "1;31") + " " + message, file=sys.stderr, flush=True)


def die(message: str, code: int = 1) -> int:
    fail(message)
    return code


def shell_join(cmd) -> str:
    return shlex.join([str(part) for part in cmd])


def run_command(
    cmd,
    *,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
    capture: bool = False,
    check: bool = True,
    quiet: bool = False,
    timeout: float | None = None,
    dry_run: bool = False,
) -> subprocess.CompletedProcess:
    if dry_run:
        print("+ " + shell_join(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")
    if not quiet:
        info("$ " + shell_join(cmd))
    try:
        result = subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd),
            env=env,
            text=True,
            capture_output=capture,
            timeout=timeout,
        )
    except FileNotFoundError as exc:
        raise DevError(f"command not found: {cmd[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise DevError(f"command timed out after {timeout}s: {shell_join(cmd)}") from exc
    if check and result.returncode != 0:
        if capture:
            if result.stdout:
                print(result.stdout.rstrip(), file=sys.stderr)
            if result.stderr:
                print(result.stderr.rstrip(), file=sys.stderr)
        raise DevError(f"command failed ({result.returncode}): {shell_join(cmd)}")
    return result


def git_cmd(*args, capture: bool = True, check: bool = True, quiet: bool = True,
            env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return run_command(
        ["git", "-C", str(ROOT), *map(str, args)],
        capture=capture,
        check=check,
        quiet=quiet,
        env=env,
    )


def git_out(*args) -> str:
    return git_cmd(*args).stdout.strip()


def git_config_get(key: str, default: str = "") -> str:
    result = git_cmd("config", "--get", key, check=False)
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else default


def git_config_set(key: str, value: str) -> None:
    git_cmd("config", key, value)


def now_iso() -> str:
    return dt.datetime.now().astimezone().replace(microsecond=0).isoformat()


def project_version() -> str:
    try:
        text = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    except OSError:
        return "0.0.0"
    match = re.search(r'set\(BETELGEUSE_VERSION\s+"([^"]+)"', text)
    return match.group(1) if match else "0.0.0"


def head_commit() -> str:
    try:
        return git_out("rev-parse", "HEAD")
    except DevError:
        return "unknown"


def command_version(cmd: list[str]) -> str:
    try:
        result = subprocess.run(cmd, text=True, capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    text = (result.stdout or result.stderr or "").strip()
    return text.splitlines()[0] if text else ""


def detect_gpu() -> dict:
    data = {"name": "", "compute_cap": "", "arch": "", "vram_mib": 0, "driver": ""}
    if not shutil.which("nvidia-smi"):
        return data
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return data
    if result.returncode != 0:
        return data
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        name, cap, mem, driver = parts[:4]
        data.update(
            name=name,
            compute_cap=cap,
            arch=cap.replace(".", "") if cap else "",
            vram_mib=int(float(mem)) if mem else 0,
            driver=driver,
        )
        break
    return data


def detect_cuda_version() -> str:
    env_version = os.environ.get("CUDA_VERSION", "").strip()
    if env_version:
        return env_version
    nvcc = shutil.which("nvcc")
    if nvcc:
        text = command_version([nvcc, "--version"])
        match = re.search(r"release\s+([0-9.]+)", text)
        if match:
            return match.group(1)
    version_json = Path("/usr/local/cuda/version.json")
    if version_json.is_file():
        try:
            payload = json.loads(version_json.read_text(encoding="utf-8"))
            return str(payload.get("cuda", {}).get("version", ""))
        except (OSError, ValueError):
            pass
    return ""


def ram_gib() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024 ** 3)
    except (ValueError, OSError, AttributeError):
        return 0.0


def disk_free_gib(path: Path = ROOT) -> float:
    try:
        usage = shutil.disk_usage(path)
        return usage.free / (1024 ** 3)
    except OSError:
        return 0.0


def default_jobs() -> int:
    env_jobs = os.environ.get("BETELGEUSE_JOBS", "").strip()
    if env_jobs.isdigit() and int(env_jobs) > 0:
        return int(env_jobs)
    cpus = os.cpu_count() or 4
    return max(1, min(cpus, 8))


def detect_host(arch_override: str | None = None) -> dict:
    gpu = detect_gpu()
    arch = arch_override or os.environ.get("BETELGEUSE_CUDA_ARCH", "").strip() or gpu["arch"]
    ccache = shutil.which("ccache")
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "cpus": os.cpu_count() or 0,
        "ram_gib": round(ram_gib(), 1),
        "disk_free_gib": round(disk_free_gib(), 1),
        "gpu": gpu,
        "cuda_arch": arch,
        "cuda_version": detect_cuda_version(),
        "ccache": ccache or "",
        "cmake": shutil.which("cmake") or "",
        "ninja": shutil.which("ninja") or "",
        "nvcc": shutil.which("nvcc") or "",
        "gcc": command_version(["gcc", "--version"]) if shutil.which("gcc") else "",
        "python": sys.version.split()[0],
        "project_version": project_version(),
        "branch": current_branch(),
        "head": head_commit(),
    }


def resolve_build_dir(value: str | None) -> Path:
    if not value:
        return ROOT / DEFAULT_BUILD_DIR
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def resolve_release_dir(value: str | None) -> Path:
    if not value:
        return ROOT / DEFAULT_RELEASE_DIR
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path)


def bin_path(build_dir: Path, name: str) -> Path:
    return build_dir / "bin" / name


def current_branch() -> str:
    try:
        branch = git_out("rev-parse", "--abbrev-ref", "HEAD")
        return branch if branch != "HEAD" else "HEAD"
    except DevError:
        return "unknown"


def require_git_repo() -> None:
    if not (ROOT / ".git").exists():
        raise DevError(f"not a git repository: {ROOT}")


def load_profile(build_dir: Path) -> dict:
    path = build_dir / "dev-profile.json"
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def cmake_cache_value(build_dir: Path, key: str) -> str:
    cache = build_dir / "CMakeCache.txt"
    if not cache.is_file():
        return ""
    prefix = key + ":"
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(prefix):
            return line.split("=", 1)[1] if "=" in line else ""
    return ""


def normalize_arch(value: str) -> str:
    value = (value or "").strip().split(";")[0]
    value = re.sub(r"-(real|virtual)$", "", value)
    return value.rstrip("af")


def model_candidates() -> list[Path]:
    candidates: list[Path] = []
    env_model = os.environ.get("BETELGEUSE_MODEL", "").strip()
    if env_model:
        candidates.append(Path(env_model).expanduser())
    home = Path.home()
    candidates.extend(
        [
            home / "Models" / "Inkling-2-Mini",
            home / "Models" / "Muse-Glimmer-1.5-30B-Betelgeuse-GGUF",
            home / "Models" / "Muse-Glimmer-1.5-30B-Betelgeuse-GGUF"
            / "Muse-Glimmer-1.5-30B-FQ4-G256.gguf",
            home / "Models" / "Qwen4-35B-A3B-GGUF",
        ]
    )
    return candidates


def find_default_model() -> Path | None:
    for candidate in model_candidates():
        if candidate.exists():
            if candidate.is_dir():
                ggufs = sorted(candidate.glob("*.gguf"))
                safetensors = sorted(candidate.glob("*.safetensors"))
                if ggufs:
                    return ggufs[0]
                if safetensors:
                    return candidate
            else:
                return candidate
    return None


def resolve_model(value: str | None, *, required: bool = True) -> Path | None:
    if value:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
    else:
        path = find_default_model()
    if path is None:
        if required:
            raise DevError(
                "model not specified and no default checkpoint found; pass --model PATH "
                "or set BETELGEUSE_MODEL"
            )
        return None
    if not path.exists():
        raise DevError(f"model path does not exist: {path}")
    return path


def basinkv_path_arg(args) -> Path | None:
    value = getattr(args, "basinkv", None) or os.environ.get("BEL_GLIMMER_BASINKV", "")
    if value:
        return Path(value).expanduser().resolve()
    cached = ROOT / ".cache" / "basinkv"
    if (cached / "integrations" / "llamacpp" / "oasiskv_ggml.h").is_file():
        return cached
    legacy = ROOT / "basinkv"
    if (legacy / "integrations" / "llamacpp" / "oasiskv_ggml.h").is_file():
        return legacy
    return None


def ensure_basinkv(destination: Path | None = None, *, fetch: bool = True) -> Path:
    destination = destination or (ROOT / ".cache" / "basinkv")
    marker = destination / "integrations" / "llamacpp" / "oasiskv_ggml.h"
    if marker.is_file():
        return destination
    if not fetch:
        raise DevError(f"BasinKV checkout not found at {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not (destination / ".git").is_dir():
        if destination.exists() and any(destination.iterdir()):
            raise DevError(f"BasinKV directory is not empty: {destination}")
        info(f"Cloning BasinKV {BASINKV_COMMIT[:7]} into {destination}")
        run_command(["git", "clone", "--quiet", BASINKV_URL, str(destination)])
    else:
        info(f"Updating BasinKV checkout in {destination}")
        run_command(["git", "-C", str(destination), "fetch", "--quiet", "origin"])
    run_command(["git", "-C", str(destination), "checkout", "--quiet", BASINKV_COMMIT])
    if not marker.is_file():
        raise DevError(f"BasinKV checkout is missing {marker}")
    return destination


def configure_build(args, *, fresh: bool = False) -> Path:
    host = detect_host(getattr(args, "arch", None))
    build_dir = resolve_build_dir(getattr(args, "build_dir", None))
    arch = host["cuda_arch"]
    if not arch:
        raise DevError(
            "could not detect CUDA compute capability; pass --arch (for example 120)"
        )
    if not shutil.which("cmake"):
        raise DevError("cmake not found in PATH")

    glimmer_mode = getattr(args, "glimmer", "auto")
    basinkv = basinkv_path_arg(args)
    fetch_basinkv = bool(getattr(args, "fetch_basinkv", False))
    if glimmer_mode == "on":
        if basinkv is None:
            basinkv = ensure_basinkv(fetch=fetch_basinkv)
        enabled_glimmer = True
    elif glimmer_mode == "off":
        enabled_glimmer = False
    else:
        if basinkv is not None and arch == "86":
            enabled_glimmer = True
        elif basinkv is not None and arch != "86":
            info(
                f"SM{arch}: Glimmer/BasinKV is validated for SM86 only, leaving it disabled"
            )
            enabled_glimmer = False
        else:
            enabled_glimmer = False
    if enabled_glimmer and basinkv is None:
        raise DevError("Glimmer build requested but no BasinKV checkout was found")

    tests_enabled = bool(getattr(args, "tests", True))
    native = not bool(getattr(args, "no_native", False))
    ccache = shutil.which("ccache")
    cmd = [
        "cmake",
        "-S",
        str(ROOT),
        "-B",
        str(build_dir),
        "-G",
        "Ninja",
        f"-DCMAKE_BUILD_TYPE={getattr(args, 'build_type', 'Release')}",
        f"-DBETELGEUSE_VERSION={project_version()}",
        "-DLLAMA_BUILD_IS_DEV=OFF",
        "-DGGML_CUDA=ON",
        f"-DGGML_CCACHE={'ON' if ccache else 'OFF'}",
        "-DGGML_CUDA_FA=ON",
        "-DGGML_CUDA_GRAPHS=ON",
        f"-DGGML_CUDA_ARCHITECTURES={arch}",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        f"-DGGML_NATIVE={'ON' if native else 'OFF'}",
        "-DLLAMA_BUILD_INKLING2_ENGINE=ON",
        "-DLLAMA_BUILD_SERVER=ON",
        f"-DLLAMA_BUILD_TESTS={'ON' if tests_enabled else 'OFF'}",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_USE_PREBUILT_UI=OFF",
        "-DLLAMA_BUILD_UI=OFF",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DCMAKE_INSTALL_RPATH=$ORIGIN;$ORIGIN/../lib",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
    ]
    if ccache:
        cmd.extend(
            [
                f"-DCMAKE_C_COMPILER_LAUNCHER={ccache}",
                f"-DCMAKE_CXX_COMPILER_LAUNCHER={ccache}",
                f"-DCMAKE_CUDA_COMPILER_LAUNCHER={ccache}",
            ]
        )
    # Prefer the distribution OpenSSL when present. The host has Homebrew on PATH,
    # and pkg-config can otherwise select Homebrew libraries and add a
    # non-portable RPATH to local binaries.
    if Path("/usr/include/openssl/ssl.h").is_file():
        for lib_dir in ("/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64"):
            ssl_lib = Path(lib_dir) / "libssl.so"
            crypto_lib = Path(lib_dir) / "libcrypto.so"
            if ssl_lib.is_file() and crypto_lib.is_file():
                cmd.extend(
                    [
                        "-DOPENSSL_ROOT_DIR=/usr",
                        "-DOPENSSL_INCLUDE_DIR=/usr/include",
                        f"-DOPENSSL_SSL_LIBRARY={ssl_lib}",
                        f"-DOPENSSL_CRYPTO_LIBRARY={crypto_lib}",
                    ]
                )
                break
    if enabled_glimmer and basinkv is not None:
        if arch != "86":
            warn(
                f"Glimmer/BasinKV is runtime-validated for SM86 only; this build targets SM{arch}"
            )
        cmd.append(f"-DBEL_GLIMMER_BASINKV={basinkv}")
    if fresh:
        cmd.append("--fresh")
    info(
        f"Configuring host build: arch={arch} gpu={host['gpu']['name'] or 'unknown'} "
        f"native={'on' if native else 'off'} glimmer={'on' if enabled_glimmer else 'off'} "
        f"tests={'on' if tests_enabled else 'off'}"
    )
    run_command(cmd)
    profile = {
        "configured_at": now_iso(),
        "project_version": project_version(),
        "arch": arch,
        "glimmer": enabled_glimmer,
        "basinkv": str(basinkv) if enabled_glimmer and basinkv else "",
        "native": native,
        "tests": tests_enabled,
        "jobs": getattr(args, "jobs", None) or default_jobs(),
        "host": host,
    }
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "dev-profile.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8"
    )
    ok(f"configured {build_dir}")
    return build_dir


def build_targets(args, *, configure: bool = False, fresh: bool = False,
                  clean_first: bool = False) -> int:
    build_dir = resolve_build_dir(getattr(args, "build_dir", None))
    if configure or not (build_dir / "CMakeCache.txt").is_file() or fresh:
        configure_build(args, fresh=fresh)
    targets = list(getattr(args, "target", None) or DEFAULT_TARGETS)
    jobs = int(getattr(args, "jobs", None) or default_jobs())
    cmd = ["cmake", "--build", str(build_dir), "--parallel", str(jobs)]
    if clean_first:
        cmd.append("--clean-first")
    cmd.extend(["--target", *targets])
    info(f"Building {len(targets)} target(s) with {jobs} job(s) in {build_dir.name}")
    run_command(cmd)
    missing = []
    for target in targets:
        output = TARGET_OUTPUTS.get(target, target)
        path = bin_path(build_dir, output)
        if not path.is_file():
            missing.append(str(path))
        else:
            size_mb = path.stat().st_size / (1024 * 1024)
            ok(f"{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({size_mb:.1f} MiB)")
    if missing:
        for path in missing:
            fail(f"expected build output missing: {path}")
        return 1
    return 0


def cmd_doctor(args) -> int:
    host = detect_host(args.arch)
    gpu = host["gpu"]
    print(color("Betelgeuse developer doctor", "1;35"))
    print(f"  repo        : {ROOT}")
    print(f"  branch      : {host['branch']} @ {host['head'][:12]}")
    print(f"  version     : {host['project_version']}")
    print(f"  OS / kernel : {host['system']} / {platform.release()}")
    print(f"  CPU / RAM   : {host['cpus']} threads, {host['ram_gib']} GiB RAM")
    print(f"  disk free   : {host['disk_free_gib']} GiB")
    if gpu["name"]:
        print(
            f"  GPU         : {gpu['name']} ({gpu['compute_cap']} / SM{gpu['arch']}), "
            f"{gpu['vram_mib']} MiB VRAM, driver {gpu['driver']}"
        )
    else:
        print("  GPU         : not detected")
    print(f"  CUDA        : {host['cuda_version'] or 'not detected'} (nvcc {host['nvcc'] or 'missing'})")
    print(f"  cmake       : {host['cmake'] or 'missing'}")
    print(f"  gcc         : {host['gcc'] or 'missing'}")
    print(f"  ninja       : {host['ninja'] or 'missing'}")
    print(f"  ccache      : {host['ccache'] or 'missing'}")
    print(f"  python      : {host['python']}")
    print(f"  suggested   : arch={host['cuda_arch'] or '?'} jobs={default_jobs()}")

    problems = []
    warnings = []
    if not (ROOT / ".git").exists():
        problems.append("not a git repository")
    if not host["cmake"]:
        problems.append("cmake is not installed")
    if not host["ninja"]:
        problems.append("ninja is not installed")
    if not host["nvcc"]:
        problems.append("nvcc is not installed")
    if not gpu["name"]:
        problems.append("nvidia-smi did not report a GPU")
    if not host["ccache"]:
        warnings.append("ccache is not installed; builds will be slower")
    if host["disk_free_gib"] < 5:
        warnings.append("less than 5 GiB free disk space")

    build_dir = resolve_build_dir(args.build_dir)
    if (build_dir / "CMakeCache.txt").is_file():
        cached_arch = normalize_arch(cmake_cache_value(build_dir, "CMAKE_CUDA_ARCHITECTURES"))
        cached_native = cmake_cache_value(build_dir, "GGML_NATIVE")
        cached_glimmer = bool(cmake_cache_value(build_dir, "BEL_GLIMMER_BASINKV"))
        print(
            f"  build       : {build_dir} (arch={cached_arch or '?'}, "
            f"native={cached_native or '?'}, glimmer={'on' if cached_glimmer else 'off'})"
        )
        if host["cuda_arch"] and cached_arch and normalize_arch(host["cuda_arch"]) != cached_arch:
            warnings.append(
                f"build arch SM{cached_arch} differs from detected SM{host['cuda_arch']}; "
                "run dev.py configure --fresh"
            )
    else:
        print(f"  build       : {build_dir} (not configured)")

    upstream = upstream_status_data(fetch=False)
    if upstream.get("tracking"):
        print(
            f"  upstream    : {upstream['remote']}/{upstream['branch']} "
            f"(ahead {upstream['ahead']}, behind {upstream['behind']})"
        )
    else:
        print(f"  upstream    : {upstream['remote']}/{upstream['branch']} (not fetched/tracking)")

    for message in warnings:
        warn(message)
    for message in problems:
        fail(message)
    if problems:
        return 1
    if warnings and args.strict:
        return 1
    ok("host is ready for local CUDA builds")
    return 0


def cmd_configure(args) -> int:
    configure_build(args, fresh=args.fresh)
    return 0


def cmd_build(args) -> int:
    return build_targets(args, configure=args.configure, fresh=args.fresh,
                         clean_first=args.clean_first)


def cmd_rebuild(args) -> int:
    return build_targets(args, configure=True, fresh=args.fresh, clean_first=True)


def run_checked(label: str, cmd, *, cwd: Path = ROOT, env=None,
                timeout: float | None = None) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [str(part) for part in cmd],
            cwd=str(cwd),
            env=env,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except FileNotFoundError:
        return False, "not found"
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    if result.returncode != 0:
        output = (result.stdout or "") + (result.stderr or "")
        return False, f"exit {result.returncode}: " + " ".join(output.strip().splitlines()[-3:])
    return True, ((result.stdout or "") + (result.stderr or "")).strip()


def smoke_server(model: Path, build_dir: Path, context: int = 512,
                 threads: int = 4) -> tuple[bool, str]:
    server = bin_path(build_dir, "bel-server")
    if not server.is_file():
        return False, f"missing {server}"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    log_path = build_dir / "smoke-server.log"
    cmd = [
        str(server),
        "-m", str(model),
        "-c", str(context),
        "-t", str(threads),
        "-ngl", "99",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-webui",
    ]
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH", str(build_dir / "bin"))
    info(f"Smoke-starting bel-server on 127.0.0.1:{port} with {model}")
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT
        )
        try:
            deadline = time.time() + 120
            healthy = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=2
                    ) as response:
                        if response.status == 200:
                            healthy = True
                            break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.5)
            if not healthy:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                return False, f"server did not become healthy (log {log_path}):\n{tail}"
            payload = json.dumps(
                {
                    "model": "smoke",
                    "messages": [{"role": "user", "content": "Say hello in one word."}],
                    "max_tokens": 8,
                    "temperature": 0,
                    "stream": False,
                }
            ).encode()
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = response.read().decode("utf-8", errors="replace")
                    if response.status != 200:
                        return False, f"chat request returned HTTP {response.status}: {body[:500]}"
                    parsed = json.loads(body)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                return False, f"chat request failed: {exc}\n{tail}"
            choices = parsed.get("choices") or []
            if not choices:
                return False, f"chat response has no choices: {body[:500]}"
            message = choices[0].get("message", {})
            content = (message.get("content") or "").strip()
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            gpu_lines = [
                line.strip()
                for line in log_text.splitlines()
                if "CUDA" in line or "offload" in line.lower() or "device" in line.lower()
            ][:4]
            detail = f"generated {len(content)} chars"
            if gpu_lines:
                detail += "; " + " | ".join(gpu_lines)
            return True, detail
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def cmd_test(args) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    if args.build:
        code = build_targets(args, configure=args.configure)
        if code:
            return code
    if not (build_dir / "CMakeCache.txt").is_file():
        return die(f"build directory is not configured: {build_dir}; run dev.py configure")
    env = os.environ.copy()
    bin_dir = build_dir / "bin"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        part for part in [str(bin_dir), env.get("LD_LIBRARY_PATH", "")] if part
    )
    version = cmake_cache_value(build_dir, "BETELGEUSE_VERSION") or project_version()
    results: list[tuple[str, bool, str]] = []

    def check(label: str, cmd, *, cwd: Path = ROOT, timeout: float = 120) -> None:
        passed, detail = run_checked(label, cmd, cwd=cwd, env=env, timeout=timeout)
        results.append((label, passed, detail))
        if passed:
            ok(f"{label}: {detail.splitlines()[0] if detail else 'passed'}")
        else:
            fail(f"{label}: {detail}")

    server = bin_path(build_dir, "bel-server")
    cli = bin_path(build_dir, "bel-cli")
    monitor = bin_path(build_dir, "bel-monitor")
    for required in (server, cli, monitor):
        if not required.is_file():
            return die(f"missing binary {required}; run dev.py build")
    check("bel-server --version", [server, "--version"])
    check("bel-cli --version", [cli, "--version"])
    check("bel-monitor --help", [monitor, "--help"])
    ink2 = bin_path(build_dir, "bel-inkling2")
    if ink2.is_file():
        results.append(("bel-inkling2 exists", True, "present"))
        ok("bel-inkling2 exists")
    else:
        results.append(("bel-inkling2 exists", False, "missing"))
        fail("bel-inkling2 exists: missing")
    if not args.no_unit:
        for name in ("test-arg-parser", "test-ink2-ngram"):
            path = bin_path(build_dir, name)
            if path.is_file():
                check(name, [path])
            elif name == "test-ink2-ngram" and not cmake_cache_value(
                build_dir, "LLAMA_BUILD_INKLING2_ENGINE"
            ) == "ON":
                results.append((name, True, "skipped (engine off)"))
            else:
                results.append((name, False, f"missing {path}"))
                fail(f"{name}: missing {path}")
        check(
            "betelgeuse CLI unit tests",
            [sys.executable, "-m", "unittest", "tools.ux.tests.test_betelgeuse_cli", "-v"],
            timeout=300,
        )
        check("installer help", ["sh", "scripts/release/install.sh", "--help"])

    smoke_model = None
    if args.smoke_model:
        smoke_model = Path(args.smoke_model).expanduser()
        if not smoke_model.is_absolute():
            smoke_model = Path.cwd() / smoke_model
    elif args.smoke:
        smoke_model = find_default_model()
        if smoke_model is None:
            warn("--smoke requested but no default model was found; skipping server smoke")
    if smoke_model is not None:
        if not smoke_model.exists():
            results.append(("server smoke", False, f"model missing: {smoke_model}"))
            fail(f"server smoke: model missing: {smoke_model}")
        else:
            passed, detail = smoke_server(
                smoke_model, build_dir, context=args.smoke_context, threads=args.smoke_threads
            )
            results.append(("server smoke", passed, detail))
            if passed:
                ok(f"server smoke: {detail}")
            else:
                fail(f"server smoke: {detail}")

    failed = [item for item in results if not item[1]]
    print()
    if failed:
        fail(f"{len(failed)} of {len(results)} checks failed")
        return 1
    ok(f"all {len(results)} checks passed (version {version})")
    return 0


def exec_binary(cmd: list[str], *, dry_run: bool) -> int:
    if dry_run:
        print("+ " + shell_join(cmd))
        return 0
    info("$ " + shell_join(cmd))
    os.execvpe(cmd[0], cmd, os.environ)
    return 0


def require_binary(build_dir: Path, name: str) -> Path:
    path = bin_path(build_dir, name)
    if not path.is_file():
        raise DevError(f"missing binary {path}; run dev.py build")
    return path


def cmd_serve(args, extra: list[str]) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    server = require_binary(build_dir, "bel-server")
    model = resolve_model(args.model)
    cmd = [str(server), "-m", str(model)]
    if args.context:
        cmd.extend(["-c", str(args.context)])
    if args.threads:
        cmd.extend(["-t", str(args.threads)])
    cmd.extend(["--host", args.host, "--port", str(args.port)])
    cmd.extend(extra)
    return exec_binary(cmd, dry_run=args.dry_run)


def cmd_cli(args, extra: list[str]) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    cli = require_binary(build_dir, "bel-cli")
    model = resolve_model(args.model)
    cmd = [str(cli), "-m", str(model)]
    if args.context:
        cmd.extend(["-c", str(args.context)])
    if args.threads:
        cmd.extend(["-t", str(args.threads)])
    cmd.extend(extra)
    return exec_binary(cmd, dry_run=args.dry_run)


def cmd_monitor(args, extra: list[str]) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    monitor = require_binary(build_dir, "bel-monitor")
    return exec_binary([str(monitor), *extra], dry_run=args.dry_run)


def cmd_bench(args, extra: list[str]) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    bench = require_binary(build_dir, "llama-bench")
    return exec_binary([str(bench), *extra], dry_run=args.dry_run)


def cmd_package(args) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    release_dir = resolve_release_dir(args.release_dir)
    for name in ("bel-server", "bel-cli", "bel-monitor"):
        require_binary(build_dir, name)
    version = args.version or project_version()
    commit = args.commit or head_commit()
    cmd = [
        sys.executable,
        str(ROOT / "scripts/release/package.py"),
        "--build-dir", str(build_dir),
        "--output-dir", str(release_dir),
        "--version", version,
        "--commit", commit,
    ]
    basinkv = args.basinkv_license
    if basinkv:
        cmd.extend(["--basinkv-license", str(Path(basinkv).expanduser())])
    else:
        for candidate in (ROOT / ".cache/basinkv/LICENSE", ROOT / "basinkv/LICENSE"):
            if candidate.is_file():
                cmd.extend(["--basinkv-license", str(candidate)])
                break
    run_command(cmd)
    if not args.no_manifests:
        run_command(
            [
                sys.executable,
                str(ROOT / "scripts/release/manifests.py"),
                "--release-dir", str(release_dir),
                "--version", version,
                "--commit", commit,
            ]
        )
    archives = sorted(release_dir.glob(f"betelgeuse-{version}-*"))
    for archive in archives:
        ok(f"package: {archive}")
    if not archives:
        return die(f"no release archive produced in {release_dir}")
    return 0


def cmd_status(args) -> int:
    host = detect_host(args.arch)
    print(color("Betelgeuse developer status", "1;35"))
    print(f"  branch/commit : {host['branch']} @ {host['head'][:12]}")
    status = git_cmd("status", "--porcelain", "--untracked-files=no").stdout.strip()
    untracked = git_cmd("status", "--porcelain").stdout.splitlines()
    tracked_dirty = [line for line in untracked if not line.startswith("??")]
    print(f"  worktree      : {'dirty' if tracked_dirty else 'clean'}"
          f" ({sum(1 for line in untracked if line.startswith('??'))} untracked)")
    upstream = upstream_status_data(fetch=False)
    if upstream.get("tracking"):
        print(
            f"  upstream      : {upstream['tracking']} "
            f"(ahead {upstream['ahead']}, behind {upstream['behind']})"
        )
    else:
        print(
            f"  upstream      : {upstream['remote']}/{upstream['branch']} "
            f"(ref {'present' if upstream['ref_exists'] else 'missing'})"
        )
    if upstream.get("last_sync"):
        print(f"  last sync     : {upstream['last_sync']}")
    build_dir = resolve_build_dir(args.build_dir)
    if (build_dir / "CMakeCache.txt").is_file():
        profile = load_profile(build_dir)
        print(
            f"  build         : {build_dir} "
            f"(arch={normalize_arch(cmake_cache_value(build_dir, 'CMAKE_CUDA_ARCHITECTURES'))}, "
            f"native={cmake_cache_value(build_dir, 'GGML_NATIVE')}, "
            f"glimmer={'on' if cmake_cache_value(build_dir, 'BEL_GLIMMER_BASINKV') else 'off'})"
        )
        if profile.get("configured_at"):
            print(f"  configured    : {profile['configured_at']}")
        rows = []
        for name in ("bel-server", "bel-cli", "bel-monitor", "bel-inkling2", "llama-bench",
                     "test-arg-parser", "test-ink2-ngram"):
            path = bin_path(build_dir, name)
            if path.is_file():
                stamp = dt.datetime.fromtimestamp(path.stat().st_mtime).astimezone()
                rows.append(f"{name} ({path.stat().st_size / (1024*1024):.1f} MiB, {stamp:%Y-%m-%d %H:%M})")
            else:
                rows.append(f"{name} (missing)")
        print("  binaries      : " + ", ".join(rows[:3]))
        print("  tests         : " + ", ".join(rows[3:]))
    else:
        print(f"  build         : {build_dir} (not configured)")
    timer_state = systemd_timer_state()
    if timer_state.get("available"):
        print(f"  upstream timer: {'active' if timer_state['active'] else 'inactive'}"
              f" ({timer_state.get('next', 'no next run')})")
    return 0


def cmd_clean(args) -> int:
    build_dir = resolve_build_dir(args.build_dir)
    targets = [build_dir]
    if args.all:
        targets.append(resolve_release_dir(args.release_dir))
    print("Paths to remove:")
    for path in targets:
        print(f"  {path}")
    if args.dry_run:
        return 0
    if not args.yes:
        return die("refusing to delete build artifacts without --yes (use --dry-run to preview)")
    root_resolved = ROOT.resolve()
    for path in targets:
        resolved = path.resolve()
        if resolved == root_resolved or root_resolved not in resolved.parents:
            return die(f"refusing to remove path outside repository: {resolved}")
        if resolved.exists():
            shutil.rmtree(resolved)
            ok(f"removed {resolved}")
        else:
            info(f"already absent: {resolved}")
    return 0


# ---- upstream tracking and periodic rebase ---------------------------------


def upstream_config() -> tuple[str, str, str]:
    remote = git_config_get(
        "betelgeuse.upstream.remote", DEFAULT_UPSTREAM_REMOTE
    )
    branch = git_config_get(
        "betelgeuse.upstream.branch", DEFAULT_UPSTREAM_BRANCH
    )
    url = ""
    result = git_cmd("remote", "get-url", remote, check=False)
    if result.returncode == 0:
        url = result.stdout.strip()
    return remote, branch, url


def upstream_ref(remote: str, branch: str) -> str:
    return f"refs/remotes/{remote}/{branch}"


def ref_exists(ref: str) -> bool:
    return git_cmd("rev-parse", "--verify", "--quiet", ref, check=False).returncode == 0


def count_ahead_behind(base_ref: str) -> tuple[int, int]:
    if not ref_exists(base_ref):
        return 0, 0
    result = git_cmd("rev-list", "--left-right", "--count", f"HEAD...{base_ref}")
    parts = result.stdout.split()
    if len(parts) != 2:
        return 0, 0
    return int(parts[0]), int(parts[1])


def upstream_status_data(*, fetch: bool = False) -> dict:
    remote, branch, url = upstream_config()
    ref = f"{remote}/{branch}"
    if fetch:
        try:
            fetch_upstream(remote, branch)
        except DevError as exc:
            warn(str(exc))
    tracking_result = git_cmd(
        "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}", check=False
    )
    tracking = tracking_result.stdout.strip() if tracking_result.returncode == 0 else ""
    ref_present = ref_exists(ref)
    ahead = behind = 0
    if ref_present:
        ahead, behind = count_ahead_behind(ref)
    dirty = bool(git_cmd("status", "--porcelain", "--untracked-files=no").stdout.strip())
    return {
        "remote": remote,
        "branch": branch,
        "url": url,
        "ref": ref,
        "ref_exists": ref_present,
        "tracking": tracking,
        "ahead": ahead,
        "behind": behind,
        "dirty": dirty,
        "last_sync": git_config_get("betelgeuse.upstream.lastSync"),
        "current_branch": current_branch(),
    }


def fetch_upstream(remote: str, branch: str) -> tuple[str, str]:
    url_result = git_cmd("remote", "get-url", remote, check=False)
    if url_result.returncode != 0 or not url_result.stdout.strip():
        raise DevError(f"upstream remote '{remote}' is not configured; run dev.py upstream setup")
    before = ""
    ref = f"{remote}/{branch}"
    if ref_exists(ref):
        before = git_out("rev-parse", ref)
    info(f"Fetching {remote}/{branch}")
    git_cmd("fetch", remote, branch, capture=False, quiet=False)
    after = git_out("rev-parse", f"{remote}/{branch}")
    return before, after


def ensure_upstream_remote(remote: str, url: str, *, update_url: bool = False) -> None:
    existing = git_cmd("remote", "get-url", remote, check=False)
    if existing.returncode != 0:
        info(f"Adding upstream remote {remote} -> {url}")
        git_cmd("remote", "add", remote, url, capture=False, quiet=False)
        return
    current = existing.stdout.strip()
    if update_url and current != url:
        info(f"Updating upstream remote {remote}: {current} -> {url}")
        git_cmd("remote", "set-url", remote, url, capture=False, quiet=False)
    elif current != url:
        info(f"Keeping existing remote {remote} -> {current}")


def cmd_upstream_setup(args) -> int:
    require_git_repo()
    remote = args.remote or git_config_get("betelgeuse.upstream.remote", DEFAULT_UPSTREAM_REMOTE)
    branch = args.branch_name or git_config_get(
        "betelgeuse.upstream.branch", DEFAULT_UPSTREAM_BRANCH
    )
    url = args.url or DEFAULT_UPSTREAM_URL
    ensure_upstream_remote(remote, url, update_url=args.update_url)
    git_config_set("betelgeuse.upstream.remote", remote)
    git_config_set("betelgeuse.upstream.branch", branch)
    fetch_upstream(remote, branch)

    branch_name = args.branch or current_branch()
    if branch_name == "HEAD":
        return die("cannot set tracking on detached HEAD; pass --branch NAME")
    if git_cmd("rev-parse", "--verify", "--quiet", f"refs/heads/{branch_name}", check=False).returncode != 0:
        return die(f"local branch not found: {branch_name}")
    tracking_ref = f"{remote}/{branch}"
    if not ref_exists(tracking_ref):
        return die(f"upstream ref not found after fetch: {tracking_ref}")
    info(f"Setting {branch_name} to track {tracking_ref} with rebase enabled")
    git_cmd("branch", "--set-upstream-to", tracking_ref, branch_name, capture=False, quiet=False)
    git_config_set(f"branch.{branch_name}.rebase", "true")
    origin = git_cmd("remote", "get-url", "origin", check=False)
    if origin.returncode == 0:
        git_config_set(f"branch.{branch_name}.pushRemote", "origin")
    git_config_set("betelgeuse.upstream.lastSync", f"{now_iso()} setup")
    ok(
        f"{branch_name} tracks {tracking_ref}; pushRemote="
        f"{git_config_get(f'branch.{branch_name}.pushRemote', '(unset)')}"
    )
    return 0


def cmd_upstream_status(args) -> int:
    data = upstream_status_data(fetch=args.fetch)
    print(color("Upstream status", "1;35"))
    print(f"  remote        : {data['remote']} ({data['url'] or 'not configured'})")
    print(f"  upstream ref  : {data['ref']} ({'present' if data['ref_exists'] else 'missing'})")
    print(f"  current branch: {data['current_branch']}")
    print(f"  tracking      : {data['tracking'] or '(not set)'}")
    if data["ref_exists"]:
        print(f"  ahead/behind  : ahead {data['ahead']}, behind {data['behind']}")
        incoming = git_out("log", "--oneline", f"HEAD..{data['ref']}", "-n", "5")
        if incoming:
            print("  incoming      :")
            for line in incoming.splitlines():
                print(f"    {line}")
    print(f"  worktree      : {'dirty' if data['dirty'] else 'clean'}")
    print(f"  last sync     : {data['last_sync'] or '(never recorded)'}")
    return 0


def cmd_upstream_fetch(args) -> int:
    require_git_repo()
    remote, branch, _ = upstream_config()
    before, after = fetch_upstream(remote, branch)
    if before == after:
        info(f"{remote}/{branch} unchanged at {after[:12]}")
    else:
        info(f"{remote}/{branch}: {before[:12] or 'new'} -> {after[:12]}")
        summary = git_out("log", "--oneline", f"{before}..{after}") if before else ""
        if summary:
            for line in summary.splitlines()[:10]:
                print(f"  {line}")
    return 0


def acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise DevError(f"another upstream rebase is already running ({path})") from exc
    handle.write(f"{os.getpid()} {now_iso()}\n")
    handle.flush()
    return handle


def cmd_upstream_rebase(args) -> int:
    require_git_repo()
    remote, branch_name, _ = upstream_config()
    ref = f"{remote}/{branch_name}"
    target_branch = args.branch or current_branch()
    if target_branch == "HEAD":
        return die("detached HEAD; pass --branch NAME")
    if git_cmd("rev-parse", "--verify", "--quiet", f"refs/heads/{target_branch}", check=False).returncode != 0:
        return die(f"local branch not found: {target_branch}")
    state_dir = Path.home() / ".local" / "state" / "betelgeuse"
    lock = None
    if not args.dry_run:
        lock = acquire_lock(state_dir / "upstream-rebase.lock")
    try:
        if not args.no_fetch:
            if args.dry_run:
                info(f"Would fetch {remote}/{branch_name}")
            else:
                fetch_upstream(remote, branch_name)
        if not ref_exists(ref):
            return die(f"upstream ref {ref} is not available; run dev.py upstream setup")
        upstream_sha = git_out("rev-parse", ref)
        head_sha = git_out("rev-parse", target_branch)
        branch_ahead = int(git_out("rev-list", "--count", f"{ref}..{target_branch}"))
        branch_behind = int(git_out("rev-list", "--count", f"{target_branch}..{ref}"))
        info(
            f"Rebasing {target_branch} onto {ref} "
            f"(ahead {branch_ahead}, behind {branch_behind})"
        )
        if branch_ahead == 0 and branch_behind == 0 and head_sha == upstream_sha:
            info(f"{target_branch} is already at {ref} ({head_sha[:12]}); nothing to do")
            if not args.dry_run:
                git_config_set(
                    "betelgeuse.upstream.lastSync",
                    f"{now_iso()} {target_branch}@{head_sha[:12]} (no-op)",
                )
            return 0
        tracked_dirty = bool(
            git_cmd("status", "--porcelain", "--untracked-files=no").stdout.strip()
        )
        if tracked_dirty:
            if args.autostash:
                info("Working tree has tracked changes; using git rebase --autostash")
            elif args.auto:
                info("Skipping scheduled rebase: working tree has tracked changes")
                return 0
            else:
                return die(
                    "working tree has tracked changes; commit/stash them or pass "
                    "--autostash"
                )
        backup_ref = f"refs/backup/{target_branch}/pre-upstream-rebase"
        if args.dry_run:
            print(f"+ git update-ref {backup_ref} {head_sha}")
            print(f"+ git rebase {ref} {target_branch}")
            if args.push:
                print(f"+ git push --force-with-lease origin {target_branch}")
            return 0
        git_cmd("update-ref", backup_ref, head_sha)
        info(f"Saved backup ref {backup_ref} -> {head_sha[:12]}")
        rebase_cmd = ["rebase"]
        if args.autostash:
            rebase_cmd.append("--autostash")
        rebase_cmd.extend([ref, target_branch])
        result = git_cmd(*rebase_cmd, capture=False, check=False, quiet=False)
        if result.returncode != 0:
            conflict = git_cmd("diff", "--name-only", "--diff-filter=U", check=False).stdout.strip()
            if conflict:
                fail("rebase stopped with conflicts in:")
                for line in conflict.splitlines():
                    print(f"  {line}")
            if args.auto or args.abort_on_conflict:
                git_cmd("rebase", "--abort", capture=False, check=False, quiet=False)
                fail("rebase aborted; backup ref and upstream ref are unchanged")
            else:
                fail(
                    "rebase needs attention; resolve conflicts then run "
                    "'git rebase --continue' or 'git rebase --abort'"
                )
            return 1
        new_sha = git_out("rev-parse", target_branch)
        sync_note = f"{now_iso()} {target_branch}@{new_sha[:12]} upstream={upstream_sha[:12]}"
        git_config_set("betelgeuse.upstream.lastSync", sync_note)
        ok(f"{target_branch} rebased to {new_sha[:12]} (upstream {upstream_sha[:12]})")
        if args.push:
            push_remote = git_config_get(
                f"branch.{target_branch}.pushRemote", "origin"
            )
            if not push_remote:
                push_remote = "origin"
            # Never force-push the upstream remote itself.
            upstream_url = git_cmd("remote", "get-url", remote, check=False).stdout.strip()
            push_url = git_cmd("remote", "get-url", push_remote, check=False).stdout.strip()
            if push_remote == remote or (push_url and push_url == upstream_url):
                return die(
                    f"refusing to push {target_branch} to upstream remote {push_remote}"
                )
            info(f"Pushing {target_branch} to {push_remote} with --force-with-lease")
            push = git_cmd(
                "push", "--force-with-lease", push_remote, target_branch,
                capture=False, check=False, quiet=False,
            )
            if push.returncode != 0:
                return die(
                    f"push to {push_remote} failed; local branch is rebased but remote "
                    "was not updated"
                )
            ok(f"pushed {target_branch} to {push_remote}")
        return 0
    finally:
        if lock is not None:
            try:
                fcntl.flock(lock, fcntl.LOCK_UN)
            finally:
                lock.close()


def systemd_user_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ".config") / "systemd" / "user"


def systemd_timer_state() -> dict:
    state = {"available": False, "active": False, "next": ""}
    unit_dir = systemd_user_dir()
    state["available"] = (unit_dir / SYSTEMD_TIMER).is_file()
    if not shutil.which("systemctl"):
        return state
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", SYSTEMD_TIMER],
            text=True, capture_output=True, timeout=5,
        )
        state["active"] = result.stdout.strip() == "active"
        listed = subprocess.run(
            ["systemctl", "--user", "list-timers", "--all", "--no-pager",
             SYSTEMD_TIMER],
            text=True, capture_output=True, timeout=5,
        )
        for line in listed.stdout.splitlines():
            if SYSTEMD_TIMER in line and "NEXT" not in line:
                state["next"] = " ".join(line.split()[:3])
                break
    except (OSError, subprocess.TimeoutExpired):
        pass
    return state


def systemd_quote(value: str) -> str:
    escaped = (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("%", "%%")
        .replace("$", "$$")
    )
    return f'"{escaped}"'


def systemd_unit_paths() -> tuple[Path, Path]:
    unit_dir = systemd_user_dir()
    return unit_dir / SYSTEMD_SERVICE, unit_dir / SYSTEMD_TIMER


def cmd_upstream_schedule(args) -> int:
    require_git_repo()
    action = args.action
    service_path, timer_path = systemd_unit_paths()
    if action == "status":
        print(f"service unit: {service_path} ({'present' if service_path.is_file() else 'missing'})")
        print(f"timer unit  : {timer_path} ({'present' if timer_path.is_file() else 'missing'})")
        if shutil.which("systemctl"):
            run_command(
                ["systemctl", "--user", "list-timers", "--all", "--no-pager", SYSTEMD_TIMER],
                capture=False, check=False, quiet=False,
            )
            if service_path.is_file() or timer_path.is_file():
                run_command(
                    ["systemctl", "--user", "status", SYSTEMD_TIMER, "--no-pager",
                     "-n", "10"],
                    capture=False, check=False, quiet=False,
                )
        log_path = Path.home() / ".local" / "state" / "betelgeuse" / "upstream-rebase.log"
        if log_path.is_file():
            print(f"\nRecent log ({log_path}):")
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n".join(lines[-15:]))
        return 0
    if action == "uninstall":
        if shutil.which("systemctl"):
            run_command(
                ["systemctl", "--user", "disable", "--now", SYSTEMD_TIMER],
                check=False, quiet=False,
            )
        for path in (service_path, timer_path):
            if path.exists():
                path.unlink()
                ok(f"removed {path}")
        if shutil.which("systemctl"):
            run_command(["systemctl", "--user", "daemon-reload"], check=False, quiet=False)
        ok("upstream periodic rebase timer uninstalled")
        return 0
    # install
    if not shutil.which("systemctl"):
        return die("systemctl not found; cannot install a user timer")
    branch = args.branch or current_branch()
    if branch == "HEAD":
        return die("detached HEAD; pass --branch NAME")
    dev_py = ROOT / "dev.py"
    python = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    log_path = Path.home() / ".local" / "state" / "betelgeuse" / "upstream-rebase.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exec_parts = [
        python, str(dev_py), "upstream", "rebase",
        "--auto", "--branch", branch,
    ]
    if args.push:
        exec_parts.append("--push")
    if args.autostash:
        exec_parts.append("--autostash")
    service_text = "\n".join(
        [
            "[Unit]",
            "Description=Rebase Betelgeuse dev branch onto upstream",
            "After=network-online.target",
            "Wants=network-online.target",
            "",
            "[Service]",
            "Type=oneshot",
            f"WorkingDirectory={ROOT}",
            f"ExecStart={' '.join(systemd_quote(part) for part in exec_parts)}",
            "Environment=GIT_TERMINAL_PROMPT=0",
            f"StandardOutput=append:{log_path}",
            f"StandardError=append:{log_path}",
            "TimeoutStartSec=300",
            "",
        ]
    )
    calendar = args.calendar
    presets = {
        "daily": "*-*-* 06:15:00",
        "hourly": "hourly",
        "weekly": "Mon *-*-* 06:15:00",
    }
    calendar = presets.get(calendar, calendar)
    timer_text = "\n".join(
        [
            "[Unit]",
            "Description=Periodic Betelgeuse upstream rebase",
            "",
            "[Timer]",
            f"OnCalendar={calendar}",
            "Persistent=true",
            "RandomizedDelaySec=300",
            f"Unit={SYSTEMD_SERVICE}",
            "",
            "[Install]",
            "WantedBy=timers.target",
            "",
        ]
    )
    service_path.parent.mkdir(parents=True, exist_ok=True)
    service_path.write_text(service_text, encoding="utf-8")
    timer_path.write_text(timer_text, encoding="utf-8")
    ok(f"wrote {service_path}")
    ok(f"wrote {timer_path}")
    run_command(["systemctl", "--user", "daemon-reload"], quiet=False)
    run_command(["systemctl", "--user", "enable", "--now", SYSTEMD_TIMER], quiet=False)
    ok(
        f"installed {SYSTEMD_TIMER} (calendar={calendar}, branch={branch}, "
        f"push={'yes' if args.push else 'no'})"
    )
    return 0


def add_build_options(parser: argparse.ArgumentParser, *, configure: bool = False) -> None:
    parser.add_argument("--build-dir", default=argparse.SUPPRESS,
                        help="CMake build directory (default: build)")
    parser.add_argument("-j", "--jobs", type=int, default=argparse.SUPPRESS,
                        help=f"parallel build jobs (default: {default_jobs()})")
    if configure:
        parser.add_argument("--arch", default=argparse.SUPPRESS,
                            help="CUDA compute capability digits, e.g. 120 (auto-detected)")
        parser.add_argument("--glimmer", choices=("auto", "on", "off"),
                            default=argparse.SUPPRESS,
                            help="Glimmer/BasinKV engine (auto: SM86 only)")
        parser.add_argument("--basinkv", default=argparse.SUPPRESS,
                            help="path to BasinKV b57cbb9 checkout")
        parser.add_argument("--fetch-basinkv", action="store_true",
                            default=argparse.SUPPRESS,
                            help="clone pinned BasinKV to .cache/basinkv when needed")
        parser.add_argument("--build-type", default=argparse.SUPPRESS,
                            help="CMake build type (default: Release)")
        parser.add_argument("--no-native", action="store_true",
                            default=argparse.SUPPRESS,
                            help="disable GGML_NATIVE host CPU tuning")
        parser.add_argument("--no-tests", dest="tests", action="store_false",
                            default=argparse.SUPPRESS,
                            help="disable LLAMA_BUILD_TESTS")
        parser.add_argument("--fresh", action="store_true",
                            default=argparse.SUPPRESS,
                            help="discard the CMake cache and configure fresh")


def build_common_defaults(args) -> None:
    for name, value in (
        ("build_dir", None),
        ("jobs", None),
        ("arch", None),
        ("glimmer", "auto"),
        ("basinkv", None),
        ("fetch_basinkv", False),
        ("build_type", "Release"),
        ("no_native", False),
        ("tests", True),
        ("fresh", False),
    ):
        if not hasattr(args, name):
            setattr(args, name, value)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Betelgeuse local development orchestration",
        epilog="Run 'dev.py <command> --help' for command-specific options.",
    )
    parser.add_argument("--build-dir", default=DEFAULT_BUILD_DIR,
                        help="default CMake build directory")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("doctor", aliases=["check"], help="check host toolchain and build health")
    p.add_argument("--arch", default=None, help="override detected CUDA arch")
    p.add_argument("--strict", action="store_true", help="treat warnings as failures")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("configure", aliases=["config"], help="configure the host-tuned CMake build")
    add_build_options(p, configure=True)
    p.set_defaults(func=cmd_configure, func_needs_extra=False)

    p = sub.add_parser("build", help="build server, CLI, monitor, engine and focused tests")
    add_build_options(p, configure=True)
    p.add_argument("--configure", action="store_true",
                   help="run configure before building even if already cached")
    p.add_argument("--clean-first", action="store_true",
                   help="remove previous build outputs before compiling")
    p.add_argument("--target", action="append",
                   help="build target (repeatable; default: focused lifecycle set)")
    p.set_defaults(func=cmd_build, func_needs_extra=False)

    p = sub.add_parser("rebuild", help="reconfigure and clean-build the focused target set")
    add_build_options(p, configure=True)
    p.add_argument("--target", action="append")
    p.set_defaults(func=cmd_rebuild, func_needs_extra=False)

    p = sub.add_parser("test", help="run focused C++, Python, CLI and optional server smoke tests")
    p.add_argument("--build-dir", default=None)
    p.add_argument("-j", "--jobs", type=int, default=None)
    p.add_argument("--build", action="store_true", help="build before testing")
    p.add_argument("--configure", action="store_true", help="configure if --build is used")
    p.add_argument("--arch", default=None)
    p.add_argument("--glimmer", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--basinkv", default=None)
    p.add_argument("--fetch-basinkv", action="store_true")
    p.add_argument("--build-type", default="Release")
    p.add_argument("--no-native", action="store_true")
    p.add_argument("--tests", action="store_true", default=True)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-unit", action="store_true", help="skip unit tests")
    p.add_argument("--smoke", action="store_true",
                   help="run an end-to-end server smoke test with the default model")
    p.add_argument("--smoke-model", help="model/checkpoint path for end-to-end smoke test")
    p.add_argument("--smoke-context", type=int, default=512)
    p.add_argument("--smoke-threads", type=int, default=4)
    p.set_defaults(func=cmd_test, func_needs_extra=False)

    p = sub.add_parser("serve", aliases=["server"], help="launch bel-server with host defaults")
    p.add_argument("--build-dir", default=None)
    p.add_argument("-m", "--model", help="model GGUF or checkpoint directory")
    p.add_argument("-c", "--context", type=int, help="context size")
    p.add_argument("-t", "--threads", type=int, help="CPU threads")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--dry-run", action="store_true", help="print command without exec")
    p.set_defaults(func=cmd_serve, func_needs_extra=True)

    p = sub.add_parser("cli", help="launch bel-cli interactive chat with host defaults")
    p.add_argument("--build-dir", default=None)
    p.add_argument("-m", "--model")
    p.add_argument("-c", "--context", type=int)
    p.add_argument("-t", "--threads", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_cli, func_needs_extra=True)

    p = sub.add_parser("monitor", help="launch bel-monitor")
    p.add_argument("--build-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_monitor, func_needs_extra=True)

    p = sub.add_parser("bench", help="launch llama-bench")
    p.add_argument("--build-dir", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_bench, func_needs_extra=True)

    p = sub.add_parser("package", help="package release archive and manifests from build/")
    p.add_argument("--build-dir", default=None)
    p.add_argument("--release-dir", default=None)
    p.add_argument("--version", default=None)
    p.add_argument("--commit", default=None)
    p.add_argument("--basinkv-license", default=None)
    p.add_argument("--no-manifests", action="store_true")
    p.set_defaults(func=cmd_package, func_needs_extra=False)

    p = sub.add_parser("status", help="show branch, upstream, build and timer status")
    p.add_argument("--build-dir", default="")
    p.add_argument("--arch", default=None)
    p.set_defaults(func=cmd_status, func_needs_extra=False)

    p = sub.add_parser("clean", help="remove build artifacts (requires --yes)")
    p.add_argument("--build-dir", default=None)
    p.add_argument("--release-dir", default=None)
    p.add_argument("--all", action="store_true", help="also remove the release directory")
    p.add_argument("--yes", action="store_true", help="confirm deletion")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_clean, func_needs_extra=False)

    up = sub.add_parser("upstream", help="track and rebase onto the original upstream repository")
    up_sub = up.add_subparsers(dest="upstream_command", required=True)

    p = up_sub.add_parser("status", help="show upstream tracking, ahead/behind and last sync")
    p.add_argument("--fetch", action="store_true", help="fetch before reporting")
    p.set_defaults(func=cmd_upstream_status, func_needs_extra=False)

    p = up_sub.add_parser("setup", help="configure upstream remote and branch tracking")
    p.add_argument("--remote", default=None, help=f"remote name (default: {DEFAULT_UPSTREAM_REMOTE})")
    p.add_argument("--url", default=None, help=f"upstream URL (default: {DEFAULT_UPSTREAM_URL})")
    p.add_argument("--branch", dest="branch", default=None,
                   help="local branch to configure (default: current branch)")
    p.add_argument("--branch-name", default=None,
                   help="upstream branch name (default: main)")
    p.add_argument("--update-url", action="store_true",
                   help="update the remote URL if it differs")
    p.set_defaults(func=cmd_upstream_setup, func_needs_extra=False)

    p = up_sub.add_parser("fetch", help="fetch the upstream branch")
    p.set_defaults(func=cmd_upstream_fetch, func_needs_extra=False)

    p = up_sub.add_parser("rebase", aliases=["sync"],
                          help="fetch upstream and rebase the dev branch onto it")
    p.add_argument("--branch", default=None, help="branch to rebase (default: current)")
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--push", action="store_true",
                   help="force-with-lease push the rebased branch to origin/pushRemote")
    p.add_argument("--autostash", action="store_true")
    p.add_argument("--auto", action="store_true",
                   help="non-interactive scheduled mode: skip dirty tree, abort conflicts")
    p.add_argument("--abort-on-conflict", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_upstream_rebase, func_needs_extra=False)

    p = up_sub.add_parser("schedule", help="install, uninstall or inspect the user systemd timer")
    p.add_argument("action", choices=("install", "uninstall", "status"),
                   nargs="?", default="status")
    p.add_argument("--branch", default=None, help="branch to rebase on schedule")
    p.add_argument("--calendar", default="daily",
                   help="systemd OnCalendar value or preset (daily/hourly/weekly)")
    p.add_argument("--push", action="store_true",
                   help="force-with-lease push to origin after scheduled rebases")
    p.add_argument("--autostash", action="store_true")
    p.set_defaults(func=cmd_upstream_schedule, func_needs_extra=False)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args, extra = parser.parse_known_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return 2
    needs_extra = getattr(args, "func_needs_extra", False)
    if extra and not needs_extra:
        fail("unrecognized arguments: " + " ".join(extra))
        return 2
    # Top-level --build-dir default only applies where subparser has no own option.
    if not hasattr(args, "build_dir") or args.build_dir in (None, ""):
        args.build_dir = getattr(args, "build_dir", None) or DEFAULT_BUILD_DIR
    if isinstance(func, object) and func.__name__ in {
        "cmd_configure", "cmd_build", "cmd_rebuild",
    }:
        # argparse.SUPPRESS kept subparser defaults absent; fill them now.
        for name, value in (
            ("arch", None), ("glimmer", "auto"), ("basinkv", None),
            ("fetch_basinkv", False), ("build_type", "Release"),
            ("no_native", False), ("tests", True), ("fresh", False),
            ("jobs", None), ("target", None),
        ):
            if not hasattr(args, name):
                setattr(args, name, value)
    if func.__name__ in {"cmd_build", "cmd_rebuild"}:
        if not hasattr(args, "configure"):
            setattr(args, "configure", False)
        if not hasattr(args, "clean_first"):
            setattr(args, "clean_first", False)
    try:
        if needs_extra:
            return int(func(args, extra) or 0)
        return int(func(args) or 0)
    except DevError as exc:
        return die(str(exc))
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
