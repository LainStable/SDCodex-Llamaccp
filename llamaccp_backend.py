"""SDCodex-Llamaccp backend: HuggingFace GGUF indexer/downloader, llama.cpp process manager, and OpenAI API proxy."""

from __future__ import annotations

import atexit
import collections
import concurrent.futures
import ctypes.util
import hmac
import json
import logging
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from urllib.parse import quote

import requests
from flask import Blueprint, Response, jsonify, request, stream_with_context

llamaccp_api = Blueprint("llamaccp_api", __name__, url_prefix="/llamaccp/api")
llamaccp_openai = Blueprint("llamaccp_openai", __name__, url_prefix="/llamaccp/v1")
logger = logging.getLogger(__name__)

_pending_skill_installs: dict[str, dict] = {}
_pending_skill_installs_lock = threading.Lock()

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
_SPLIT_SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"(?:^|[._-])((?:IQ|Q)\d+_[A-Z0-9_]+|F16|F32|BF16|Q8_0|Q4_0|Q4_1|Q5_0|Q5_1)(?:[._-]|$)", re.IGNORECASE)

_server_lock = threading.Lock()
_server_proc: subprocess.Popen | None = None
_server_port: int | None = None
_server_model: dict | None = None
_server_options: dict = {}
_server_started_at: float = 0.0
_server_logs: collections.deque[str] = collections.deque(maxlen=400)

_dl_lock = threading.Lock()
_dl_cancel = threading.Event()
_dl_state: dict = {
    "active": False,
    "state": "idle",
    "repo_id": "",
    "filename": "",
    "current": 0,
    "total": 0,
    "speed_bps": 0,
    "detail": "",
    "message": "",
    "started_at": 0.0,
    "error": "",
}

_bin_lock = threading.Lock()
_bin_state: dict = {
    "active": False,
    "state": "idle",
    "tag": "",
    "variant": "",
    "current": 0,
    "total": 0,
    "detail": "",
    "message": "",
    "started_at": 0.0,
    "error": "",
}

_load_lock = threading.Lock()
_load_state: dict = {
    "active": False,
    "state": "idle",
    "model_name": "",
    "current": 0,
    "total": 100,
    "detail": "",
    "message": "",
    "started_at": 0.0,
}

DEFAULT_OPTIONS = {
    "ctx_size": 8192,
    "n_gpu_layers": 99,
    "threads": 0,
    "batch_size": 2048,
    "ubatch_size": 512,
    "parallel": 1,
    "n_predict": -1,
    "flash_attn": True,
    "jinja": True,
    "reasoning_format": "auto",
    "cache_type_k": "f16",
    "cache_type_v": "f16",
    "split_mode": "layer",
    "rope_scaling": "",
    "rope_freq_base": 0.0,
    "rope_freq_scale": 0.0,
    "kv_offload": True,
    "mmap": True,
    "mlock": False,
    "cont_batching": True,
    "metrics": False,
    "temp": 0.8,
    "top_p": 0.95,
    "top_k": 40,
    "min_p": 0.05,
    "repeat_penalty": 1.0,
    "extra_args": "",
}


def _core_session_missing() -> bool:
    try:
        from sdcodex import auth as core_auth
    except Exception:
        return False
    try:
        return core_auth.current_user() is None
    except Exception:
        return True


def _core_is_admin() -> bool:
    try:
        from sdcodex import auth as core_auth
        user = core_auth.current_user()
        return bool(user and getattr(user, "is_admin", False))
    except Exception:
        return True


@llamaccp_api.before_request
def _api_auth_guard():
    if _core_session_missing():
        return jsonify({"error": "unauthorized"}), 401
    return None


@llamaccp_openai.before_request
def _openai_auth_guard():
    if request.method == "OPTIONS":
        return None
    # Logged-in SDCodex browser sessions (Chat page) are always allowed.
    if not _core_session_missing():
        return None
    cfg = load_settings()
    expected = (cfg.get("api_key") or os.environ.get("LLAMACPP_API_KEY") or "").strip()
    if not expected:
        return None
    auth_hdr = request.headers.get("Authorization", "")
    token = ""
    if auth_hdr.lower().startswith("bearer "):
        token = auth_hdr[7:].strip()
    elif request.headers.get("x-api-key"):
        token = request.headers.get("x-api-key", "").strip()
    if token and hmac.compare_digest(token, expected):
        return None
    return jsonify({
        "error": {
            "message": "Invalid or missing API key",
            "type": "invalid_request_error",
            "code": "invalid_api_key",
        }
    }), 401


def _plugin_dir() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _workspace_root() -> str:
    cur = _plugin_dir()
    for _ in range(5):
        if os.path.isdir(os.path.join(cur, "plugins")) and os.path.isdir(os.path.join(cur, "backend")):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return os.path.abspath(os.path.join(_plugin_dir(), "..", ".."))


def _is_dir_writable(path: str) -> bool:
    try:
        os.makedirs(path, exist_ok=True)
        return os.access(path, os.W_OK)
    except OSError:
        return False


def _resolve_storage_dir(env_var: str, folder_name: str) -> str:
    candidates = []
    env_val = (os.environ.get(env_var) or "").strip()
    if env_val:
        candidates.append(env_val)
    if os.path.isdir("/data") and os.access("/data", os.W_OK):
        candidates.append(f"/data/{folder_name}")
    candidates.append(os.path.join(_workspace_root(), folder_name))
    candidates.append(os.path.join("/tmp", "sdcodex_llamaccp", folder_name))

    for cand in candidates:
        if _is_dir_writable(cand):
            return os.path.abspath(cand)
    return os.path.abspath(candidates[-1])


def get_models_dir() -> str:
    return _resolve_storage_dir("LLAMACPP_MODELS", "llamaccp_models")


def get_secondary_models_dir() -> str:
    """Resolve optional secondary GGUF scan directory from LLAMACPP_MODELS_SECONDARY."""
    raw = (os.environ.get("LLAMACPP_MODELS_SECONDARY") or "").strip()
    if not raw:
        return ""
    resolved = os.path.abspath(raw)
    if os.path.realpath(resolved) == os.path.realpath(get_models_dir()):
        return ""
    return resolved


def get_ollama_models_dir() -> str:
    """Resolve optional Ollama models directory from LLAMACPP_OLLAMA_MODELS."""
    raw = (os.environ.get("LLAMACPP_OLLAMA_MODELS") or "").strip()
    if not raw:
        return ""
    resolved = os.path.abspath(raw)
    if os.path.isdir(os.path.join(resolved, "models", "manifests")) and not os.path.isdir(
        os.path.join(resolved, "manifests")
    ):
        resolved = os.path.join(resolved, "models")
    if not os.path.isdir(os.path.join(resolved, "manifests")):
        return ""
    return resolved


def _ollama_display_info(rel_manifest: str) -> tuple[str, str, str]:
    """Return (display_name, tag, hf_repo_id) for an Ollama manifest rel_path."""
    parts = [p for p in rel_manifest.replace("\\", "/").split("/") if p]
    if len(parts) >= 4:
        registry, namespace, model, tag = parts[0], parts[1], parts[2], "/".join(parts[3:])
        hf_repo = f"{namespace}/{model}" if registry in ("hf.co", "huggingface.co") else ""
        disp = f"{model}:{tag}" if namespace == "library" else f"{namespace}/{model}:{tag}"
        return disp, tag, hf_repo
    if len(parts) >= 2:
        return f"{parts[-2]}:{parts[-1]}", parts[-1], ""
    return rel_manifest, "", ""


def _ollama_manifest_blob(ollama_root: str, manifest_path: str) -> tuple[str | None, int]:
    """Parse an Ollama manifest JSON and return (blob_abs_path, size_bytes)."""
    try:
        with open(manifest_path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None, 0
    layers = data.get("layers") if isinstance(data, dict) else None
    if not isinstance(layers, list):
        return None, 0
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = str(layer.get("digest") or "").strip()
            if not digest:
                continue
            blob_name = digest.replace(":", "-", 1)
            blob_path = os.path.join(ollama_root, "blobs", blob_name)
            if os.path.isfile(blob_path):
                try:
                    size = int(layer.get("size") or os.path.getsize(blob_path))
                except OSError:
                    size = 0
                return blob_path, size
    return None, 0


def _model_roots() -> list[tuple[str, str]]:
    """Return [(rel_prefix, abs_dir), ...] for primary and optional secondary roots."""
    roots: list[tuple[str, str]] = [("", get_models_dir())]
    sec = get_secondary_models_dir()
    if sec and os.path.isdir(sec):
        roots.append(("@secondary/", sec))
    return roots


def _hf_cache_repo_from_path(rel_path: str) -> str:
    """Extract 'owner/repo' from a HuggingFace hub cache path (models--owner--repo)."""
    for part in (rel_path or "").replace("\\", "/").split("/"):
        if part.startswith("models--"):
            rest = part[len("models--"):]
            if "--" in rest:
                owner, repo = rest.split("--", 1)
                if owner and repo:
                    return f"{owner}/{repo}"
    return ""


def _resolve_model_path(rel_path: str) -> tuple[str | None, str | None]:
    """Resolve a model rel_path across primary, secondary, and Ollama directories."""
    rel = (rel_path or "").strip().replace("\\", "/")
    if not rel:
        return None, None
    if rel.startswith("@ollama/"):
        ollama_root = get_ollama_models_dir()
        if not ollama_root:
            return None, None
        manifests_root = os.path.abspath(os.path.join(ollama_root, "manifests"))
        sub = rel[len("@ollama/"):]
        manifest_path = os.path.abspath(os.path.join(manifests_root, sub))
        if os.path.commonpath((manifests_root, manifest_path)) != manifests_root or not os.path.isfile(manifest_path):
            return None, None
        blob_path, _ = _ollama_manifest_blob(ollama_root, manifest_path)
        if not blob_path:
            return None, None
        return os.path.abspath(ollama_root), os.path.realpath(blob_path)
    if rel.startswith("@secondary/"):
        sec = get_secondary_models_dir()
        if not sec or not os.path.isdir(sec):
            return None, None
        root = os.path.abspath(sec)
        sub = rel[len("@secondary/"):]
    else:
        root = os.path.abspath(get_models_dir())
        sub = rel
    joined = os.path.abspath(os.path.join(root, sub))
    if os.path.commonpath((root, joined)) != root or not os.path.isfile(joined):
        return None, None
    return root, os.path.realpath(joined)


def get_config_dir() -> str:
    return _resolve_storage_dir("LLAMACPP_CONFIG", "llamaccp_config")


def get_extensions_dir() -> str:
    cfg = load_settings() if "load_settings" in globals() else {}
    custom = str(cfg.get("extensions_dir") or "").strip()
    if custom:
        os.makedirs(custom, exist_ok=True)
        return os.path.abspath(custom)
    return _resolve_storage_dir("LLAMACPP_EXTENSIONS", "llamaccp_extensions")


def _settings_file() -> str:
    return os.path.join(get_config_dir(), "settings.json")


def load_settings() -> dict:
    cfg = {
        "llama_server_bin": "",
        "api_key": "",
        "hf_token": "",
        "default_options": dict(DEFAULT_OPTIONS),
    }
    path = _settings_file()
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                cfg.update({k: v for k, v in raw.items() if k != "default_options"})
                if isinstance(raw.get("default_options"), dict):
                    cfg["default_options"] = {**DEFAULT_OPTIONS, **raw["default_options"]}
        except Exception:
            pass
    return cfg


def save_settings(updates: dict) -> dict:
    cfg = load_settings()
    for key in ("llama_server_bin", "api_key", "hf_token", "extensions_dir"):
        if key in updates:
            cfg[key] = str(updates.get(key) or "").strip()
    if isinstance(updates.get("default_options"), dict):
        cfg["default_options"] = {**cfg["default_options"], **updates["default_options"]}
    if isinstance(updates.get("model_favorites"), list):
        cfg["model_favorites"] = list(dict.fromkeys(
            str(item).strip() for item in updates["model_favorites"]
            if isinstance(item, str) and item.strip() and len(item) <= 2048
        ))
    with open(_settings_file(), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def get_bin_dir() -> str:
    for cand in (
        os.path.join(get_config_dir(), "bin"),
        os.path.join(_workspace_root(), "llamaccp_config", "bin"),
        os.path.join("/tmp", "sdcodex_llamaccp", "bin"),
    ):
        if _is_dir_writable(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join("/tmp", "sdcodex_llamaccp", "bin"))


def _managed_bin_path() -> str:
    return os.path.join(get_bin_dir(), "llama-server")


def _bin_version_file() -> str:
    return os.path.join(get_bin_dir(), "version.json")


def _read_bin_version() -> dict:
    path = _bin_version_file()
    if os.path.isfile(path):
        try:
            with open(path, encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                return raw
        except Exception:
            pass
    return {}


def resolve_llama_server_bin(cfg: dict | None = None) -> str:
    cfg = cfg or load_settings()
    candidates = [
        cfg.get("llama_server_bin", ""),
        os.environ.get("LLAMACPP_BIN", ""),
        _managed_bin_path(),
        shutil.which("llama-server") or "",
        "/home/naked/ai/llama.cpp/build/bin/llama-server",
        "/usr/local/bin/llama-server",
        "/opt/llama.cpp/build/bin/llama-server",
        "/usr/bin/llama-server",
    ]
    for c in candidates:
        c = (c or "").strip()
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return ""


def _detect_gpu() -> dict:
    arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "x64"
    cuda = False
    vulkan = False
    gpu_name = ""
    driver = ""

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=3,
            )
            if res.returncode == 0 and res.stdout.strip():
                line = res.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",", 1)]
                gpu_name = parts[0] if parts else ""
                driver = parts[1] if len(parts) > 1 else ""
                cuda = True
        except Exception:
            pass

    if not cuda:
        cuda_libs = (
            ctypes.util.find_library("cuda") or "",
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
            "/usr/local/nvidia/lib64/libcuda.so.1",
            "/dev/nvidia0",
        )
        cuda = any(p and os.path.exists(p) for p in cuda_libs)

    if os.path.exists("/dev/dri/renderD128") and (
        ctypes.util.find_library("vulkan") or os.path.exists("/usr/lib/x86_64-linux-gnu/libvulkan.so.1")
    ):
        vulkan = True

    return {
        "arch": arch,
        "cuda": cuda,
        "vulkan": vulkan,
        "gpu_name": gpu_name,
        "driver": driver,
    }


def _select_variant(requested: str = "auto", gpu_info: dict | None = None) -> str:
    gpu_info = gpu_info or _detect_gpu()
    arch = gpu_info["arch"]
    req = (requested or "auto").strip().lower()
    if req == "auto":
        if gpu_info["cuda"]:
            return "cuda-12.8-x64" if arch == "x64" else "cuda-13.5-arm64"
        if gpu_info["vulkan"]:
            return f"vulkan-{arch}"
        return arch
    if req in ("cuda", "cuda-12.8"):
        return "cuda-12.8-x64" if arch == "x64" else "cuda-13.5-arm64"
    if req == "cuda-13.5":
        return f"cuda-13.5-{arch}"
    if req == "vulkan":
        return f"vulkan-{arch}"
    if req == "cpu":
        return arch
    return req


def _gh_headers() -> dict[str, str]:
    headers = {"User-Agent": "SDCodex-Llamaccp/1.0", "Accept": "application/vnd.github+json"}
    gh_tok = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"
    return headers


def _fetch_latest_llamacpp_release(variant: str = "auto") -> dict:
    gpu_info = _detect_gpu()
    sel_variant = _select_variant(variant, gpu_info)
    r = requests.get(
        "https://api.github.com/repos/ggml-org/llama.cpp/releases",
        params={"per_page": 10},
        headers=_gh_headers(),
        timeout=15,
    )
    r.raise_for_status()
    releases = r.json()
    for rel in releases if isinstance(releases, list) else []:
        tag = str(rel.get("tag_name") or "")
        if not re.match(r"^b\d+$", tag):
            continue
        assets = rel.get("assets") or []
        main_name = f"llama-{tag}-bin-ubuntu-{sel_variant}.tar.gz"
        cudart_name = f"cudart-llama-{tag}-bin-ubuntu-{sel_variant}.tar.gz"
        main_asset = next((a for a in assets if a.get("name") == main_name), None)
        if not main_asset:
            continue
        selected = [main_asset]
        if sel_variant.startswith("cuda-"):
            cudart_asset = next((a for a in assets if a.get("name") == cudart_name), None)
            if cudart_asset:
                selected.append(cudart_asset)
        return {
            "tag": tag,
            "variant": sel_variant,
            "release_url": rel.get("html_url", f"https://github.com/ggml-org/llama.cpp/releases/tag/{tag}"),
            "assets": [
                {"name": a["name"], "url": a["browser_download_url"], "size": int(a.get("size") or 0)}
                for a in selected
            ],
            "gpu": gpu_info,
        }
    raise RuntimeError(f"No matching llama.cpp Ubuntu release found for variant '{sel_variant}'")


def _extract_tarball_to_bin(tar_path: str, bin_dir: str) -> None:
    stage_dir = os.path.join(bin_dir, "_stage")
    if os.path.isdir(stage_dir):
        shutil.rmtree(stage_dir, ignore_errors=True)
    os.makedirs(stage_dir, exist_ok=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            members = []
            for m in tf.getmembers():
                # Reject path traversal or symlinks escaping stage_dir
                norm = os.path.normpath(m.name)
                if norm.startswith("..") or os.path.isabs(norm):
                    continue
                if m.issym() or m.islnk():
                    target_norm = os.path.normpath(os.path.join(os.path.dirname(norm), m.linkname))
                    if target_norm.startswith("..") or os.path.isabs(target_norm):
                        continue
                members.append(m)
            tf.extractall(stage_dir, members=members)

        # Copy binaries and shared libraries from wherever they live inside the archive into bin_dir
        for root_dir, _, files in os.walk(stage_dir):
            for fname in files:
                src = os.path.join(root_dir, fname)
                if fname == "llama-server" or fname.startswith("llama-") or ".so" in fname:
                    dst = os.path.join(bin_dir, fname)
                    if os.path.islink(src):
                        linkto = os.readlink(src)
                        if os.path.lexists(dst):
                            os.remove(dst)
                        os.symlink(linkto, dst)
                    else:
                        shutil.move(src, dst)
                        if fname == "llama-server" or fname.startswith("llama-"):
                            os.chmod(dst, 0o755)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def start_binary_install(variant: str = "auto") -> tuple[bool, str]:
    with _bin_lock:
        if _bin_state["active"]:
            return False, "llama.cpp binary download already in progress"
        _bin_state.update({
            "active": True,
            "state": "running",
            "tag": "",
            "variant": variant,
            "current": 0,
            "total": 0,
            "detail": "Checking latest llama.cpp release…",
            "message": "",
            "started_at": time.time(),
            "error": "",
        })

    def _worker():
        bin_dir = get_bin_dir()
        temp_files: list[str] = []
        try:
            rel = _fetch_latest_llamacpp_release(variant)
            tag = rel["tag"]
            sel_variant = rel["variant"]
            assets = rel["assets"]
            total_bytes = sum(a["size"] for a in assets)
            with _bin_lock:
                _bin_state.update({
                    "tag": tag,
                    "variant": sel_variant,
                    "total": total_bytes,
                    "detail": f"Downloading llama.cpp {tag} ({sel_variant})",
                })

            done_bytes = 0
            for idx, asset in enumerate(assets):
                tar_path = os.path.join(bin_dir, f".tmp_{asset['name']}")
                temp_files.append(tar_path)
                with _bin_lock:
                    _bin_state["detail"] = f"Downloading {asset['name']} ({idx + 1}/{len(assets)})"
                with requests.get(asset["url"], headers={"User-Agent": "SDCodex-Llamaccp/1.0"}, stream=True, timeout=(15, 120)) as resp:
                    resp.raise_for_status()
                    with open(tar_path, "wb") as out:
                        for chunk in resp.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            out.write(chunk)
                            done_bytes += len(chunk)
                            with _bin_lock:
                                _bin_state["current"] = done_bytes

            with _bin_lock:
                _bin_state["detail"] = f"Extracting llama.cpp {tag}…"
            for tar_path in temp_files:
                _extract_tarball_to_bin(tar_path, bin_dir)

            srv_bin = _managed_bin_path()
            if not os.path.isfile(srv_bin):
                raise RuntimeError("llama-server binary missing after archive extraction")
            os.chmod(srv_bin, 0o755)

            with open(_bin_version_file(), "w", encoding="utf-8") as vf:
                json.dump({
                    "tag": tag,
                    "variant": sel_variant,
                    "bin_path": srv_bin,
                    "installed_at": time.time(),
                }, vf, indent=2)

            with _bin_lock:
                _bin_state.update({
                    "active": False,
                    "state": "completed",
                    "detail": f"Installed llama.cpp {tag} ({sel_variant})",
                    "message": f"Installed llama.cpp {tag} ({sel_variant})",
                })
        except Exception as exc:
            logger.warning("llama.cpp binary install failed: %s", exc)
            with _bin_lock:
                _bin_state.update({
                    "active": False,
                    "state": "error",
                    "error": str(exc),
                    "message": f"Binary install failed: {exc}",
                })
        finally:
            for tf in temp_files:
                try:
                    if os.path.exists(tf):
                        os.remove(tf)
                except OSError:
                    pass

    threading.Thread(target=_worker, daemon=True, name="llamaccp-bin-install").start()
    return True, "Started llama.cpp binary download"


def ensure_binary_installed_async() -> None:
    """Auto-download llama.cpp binaries on plugin init if none are found."""
    if resolve_llama_server_bin():
        return
    start_binary_install("auto")


def _resolve_hf_token(cfg: dict | None = None) -> str:
    cfg = cfg or load_settings()
    token = (cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "").strip()
    if token:
        return token
    try:
        from sdcodex.models import Setting, db
        row = db.session.get(Setting, "hf_token")
        if row and (row.value or "").strip():
            return row.value.strip()
    except Exception:
        pass
    # Fallback to ComfyCaption's saved HF token if present so a single key works across both.
    cc_candidates = [
        os.path.join(_workspace_root(), "plugins", "ComfyCaption", "caption_models_settings.json"),
        "/data/caption_models/settings.json",
    ]
    for p in cc_candidates:
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    raw = json.load(f)
                t = (raw.get("hf_token") or "").strip()
                if t:
                    return t
            except Exception:
                pass
    return ""


def _hf_headers(cfg: dict | None = None) -> dict[str, str]:
    token = _resolve_hf_token(cfg)
    headers = {"User-Agent": "SDCodex-Llamaccp/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _extract_quant(filename: str) -> str:
    m = _QUANT_RE.search(filename)
    return m.group(1).upper() if m else ""


def _is_mmproj_filename(filename: str) -> bool:
    return "mmproj" in (filename or "").lower()


def _read_sidecar_card(model_abs_path: str) -> dict | None:
    folder = os.path.dirname(model_abs_path)
    stem = os.path.splitext(model_abs_path)[0]
    for cand in (f"{stem}.llamaccp.json", os.path.join(folder, "llamaccp-card.json")):
        if os.path.isfile(cand):
            try:
                with open(cand, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return None


def _list_local_models() -> list[dict]:
    items = []
    for prefix, root in _model_roots():
        shard_sizes: dict[tuple[str, str], int] = {}
        all_gguf: list[str] = []
        visited_dirs: set[tuple[int, int]] = set()

        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            try:
                dst = os.stat(dirpath)
                key = (dst.st_dev, dst.st_ino)
                if key in visited_dirs:
                    dirnames[:] = []
                    continue
                visited_dirs.add(key)
            except OSError:
                dirnames[:] = []
                continue

            for fname in sorted(filenames):
                if fname.lower().endswith(".gguf"):
                    full = os.path.join(dirpath, fname)
                    all_gguf.append(full)
                    m = _SPLIT_SHARD_RE.match(fname)
                    if m:
                        skey = (dirpath, m.group("stem").lower())
                        try:
                            shard_sizes[skey] = shard_sizes.get(skey, 0) + os.path.getsize(full)
                        except OSError:
                            pass

        for full in sorted(all_gguf):
            fname = os.path.basename(full)
            dirpath = os.path.dirname(full)
            m = _SPLIT_SHARD_RE.match(fname)
            total_size = None
            if m:
                if int(m.group("part")) != 1:
                    continue
                total_size = shard_sizes.get((dirpath, m.group("stem").lower()))

            try:
                st = os.stat(full)
            except OSError:
                continue
            rel = prefix + os.path.relpath(full, root).replace("\\", "/")
            card = _read_sidecar_card(full) or {}
            repo_id = card.get("repo_id") or _hf_cache_repo_from_path(rel)
            has_local_readme = os.path.isfile(os.path.join(dirpath, "README.md"))
            items.append({
                "name": fname,
                "rel_path": rel,
                "source": "secondary" if prefix else "primary",
                "size": total_size if total_size is not None else st.st_size,
                "mtime": st.st_mtime,
                "quant": _extract_quant(fname),
                "repo_id": repo_id,
                "has_card": bool(card.get("readme") or repo_id or has_local_readme),
                "sharded": bool(m),
                "is_mmproj": _is_mmproj_filename(fname),
            })

    ollama_root = get_ollama_models_dir()
    if ollama_root:
        manifests_root = os.path.join(ollama_root, "manifests")
        for dirpath, _, filenames in os.walk(manifests_root, followlinks=True):
            for fname in sorted(filenames):
                if fname.startswith("."):
                    continue
                manifest_path = os.path.join(dirpath, fname)
                blob_path, layer_size = _ollama_manifest_blob(ollama_root, manifest_path)
                if not blob_path:
                    continue
                try:
                    st = os.stat(blob_path)
                except OSError:
                    continue
                rel_manifest = os.path.relpath(manifest_path, manifests_root).replace("\\", "/")
                disp_name, tag, hf_repo = _ollama_display_info(rel_manifest)
                card = _read_sidecar_card(blob_path) or {}
                repo_id = card.get("repo_id") or hf_repo or f"ollama/{disp_name}"
                items.append({
                    "name": disp_name,
                    "rel_path": f"@ollama/{rel_manifest}",
                    "source": "ollama",
                    "size": layer_size or st.st_size,
                    "mtime": st.st_mtime,
                    "quant": _extract_quant(tag) if _extract_quant(tag) != "GGUF" else (tag.upper() if tag else "OLLAMA"),
                    "repo_id": repo_id,
                    "has_card": bool(card.get("readme") or hf_repo),
                    "sharded": False,
                    "is_mmproj": False,
                })
    return items


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _configured_server_bind() -> tuple[str, int]:
    raw = (os.environ.get("LLAMACPP_API_PORT") or "").strip()
    if raw:
        try:
            port = int(raw.split("/", 1)[0])
            if 1 <= port <= 65535:
                return "0.0.0.0", port
        except ValueError:
            pass
    return "127.0.0.1", _pick_free_port()


def _stop_server_process() -> None:
    global _server_proc, _server_port, _server_model, _server_started_at
    with _server_lock:
        proc = _server_proc
        _server_proc = None
        _server_port = None
        _server_model = None
        _server_started_at = 0.0
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=8)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
    with _load_lock:
        if _load_state["active"]:
            _load_state["active"] = False
            _load_state["state"] = "cancelled"
            _load_state["message"] = "Model loading cancelled"


atexit.register(_stop_server_process)


def _update_load_progress_from_log(line: str) -> None:
    low = line.lower()
    with _load_lock:
        if not _load_state["active"]:
            return
        cur = _load_state["current"]
        if "loaded meta data" in low or "llama_model_loader" in low:
            if cur < 25:
                _load_state["current"] = 25
                _load_state["message"] = "Reading GGUF metadata…"
        elif "load_tensors" in low or "offloading" in low or "ggml_cuda" in low or "ggml_vulkan" in low:
            if cur < 50:
                _load_state["current"] = 50
                _load_state["message"] = "Loading model tensors…"
        elif "mtmd" in low or "clip_model_load" in low or "mmproj" in low:
            if cur < 65:
                _load_state["current"] = 65
                _load_state["message"] = "Loading vision projector (mmproj)…"
        elif "llama_context" in low or "kv_cache" in low or "kv self" in low:
            if cur < 80:
                _load_state["current"] = 80
                _load_state["message"] = "Allocating KV cache & context…"
        elif "server is listening" in low or "model loaded" in low:
            if cur < 95:
                _load_state["current"] = 95
                _load_state["message"] = "Finalizing llama-server…"


def _stream_process_logs(proc: subprocess.Popen) -> None:
    stream = proc.stdout
    if stream is None:
        return
    try:
        for raw_line in iter(stream.readline, ""):
            line = raw_line.rstrip("\r\n")
            if line:
                _server_logs.append(line)
                _update_load_progress_from_log(line)
    except Exception:
        pass


def _server_health_snapshot() -> dict:
    with _server_lock:
        proc = _server_proc
        port = _server_port
        model = dict(_server_model) if _server_model else None
        options = dict(_server_options)
        started_at = _server_started_at

    running = proc is not None and proc.poll() is None and port is not None
    healthy = False
    if running and port is not None:
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.5)
            healthy = r.status_code == 200
        except Exception:
            healthy = False

    return {
        "running": running,
        "healthy": healthy,
        "pid": proc.pid if running and proc else None,
        "port": port if running else None,
        "model": model if running else None,
        "options": options if running else {},
        "started_at": started_at if running else 0.0,
    }


def _openai_base_urls() -> dict:
    origin = request.host_url.rstrip("/") if request else ""
    return {
        "external": f"{origin}/llamaccp/v1" if origin else "/llamaccp/v1",
        "internal": "http://127.0.0.1:5000/llamaccp/v1",
        "relative": "/llamaccp/v1",
    }


# --------------------------------------------------------------------------- #
#  Status, Task & Settings
# --------------------------------------------------------------------------- #

def _binary_status_snapshot() -> dict:
    ver = _read_bin_version()
    gpu = _detect_gpu()
    bin_path = resolve_llama_server_bin()
    with _bin_lock:
        bstate = dict(_bin_state)
    return {
        "bin_path": bin_path,
        "available": bool(bin_path),
        "installed_tag": ver.get("tag", ""),
        "installed_variant": ver.get("variant", ""),
        "installed_at": ver.get("installed_at", 0),
        "gpu": gpu,
        "downloading": bool(bstate["active"]),
        "state": bstate["state"],
        "current": bstate["current"],
        "total": bstate["total"],
        "detail": bstate["detail"],
        "message": bstate["message"],
        "error": bstate["error"],
    }


@llamaccp_api.get("/status")
def api_status():
    cfg = load_settings()
    bin_path = resolve_llama_server_bin(cfg)
    srv = _server_health_snapshot()
    return jsonify({
        "ok": True,
        "models_dir": get_models_dir(),
        "secondary_models_dir": get_secondary_models_dir(),
        "ollama_models_dir": get_ollama_models_dir(),
        "config_dir": get_config_dir(),
        "extensions_dir": get_extensions_dir(),
        "llama_server_bin": bin_path,
        "llama_server_available": bool(bin_path),
        "binary": _binary_status_snapshot(),
        "api_key_set": bool((cfg.get("api_key") or os.environ.get("LLAMACPP_API_KEY") or "").strip()),
        "hf_token_set": bool(_resolve_hf_token(cfg)),
        "default_options": cfg.get("default_options", DEFAULT_OPTIONS),
        "openai_endpoints": _openai_base_urls(),
        "server": srv,
    })


@llamaccp_api.get("/task")
def api_task_status():
    with _dl_lock:
        dl = dict(_dl_state)
    if dl["active"]:
        total = dl["total"] or 0
        current = dl["current"] or 0
        pct = f" ({int(current * 100 / total)}%)" if total > 0 else ""
        return jsonify({
            "active": True,
            "state": dl["state"],
            "current": current,
            "total": total,
            "detail": f"{dl['filename']}{pct}" if dl["filename"] else dl["detail"],
            "message": dl["message"],
            "started_at": dl["started_at"],
        })
    with _bin_lock:
        bs = dict(_bin_state)
    if bs["active"]:
        total = bs["total"] or 0
        current = bs["current"] or 0
        pct = f" ({int(current * 100 / total)}%)" if total > 0 else ""
        return jsonify({
            "active": True,
            "state": bs["state"],
            "current": current,
            "total": total,
            "detail": f"{bs['detail']}{pct}",
            "message": bs["message"],
            "started_at": bs["started_at"],
        })
    with _load_lock:
        ls = dict(_load_state)
    if ls["active"]:
        return jsonify({
            "active": True,
            "state": ls["state"],
            "current": ls["current"],
            "total": ls["total"],
            "detail": ls["detail"],
            "message": ls["message"],
            "started_at": ls["started_at"],
        })
    return jsonify({
        "active": False,
        "state": dl["state"] if dl["state"] != "idle" else (bs["state"] if bs["state"] != "idle" else ls["state"]),
        "current": 0,
        "total": 0,
        "detail": dl["detail"] or bs["detail"] or ls["detail"],
        "message": dl["message"] or bs["message"] or ls["message"],
        "started_at": dl["started_at"] or bs["started_at"] or ls["started_at"],
    })


@llamaccp_api.post("/task/stop")
def api_task_stop():
    with _dl_lock:
        dl_active = bool(_dl_state["active"])
    if dl_active:
        _dl_cancel.set()
        with _dl_lock:
            _dl_state["state"] = "cancelling"
            _dl_state["message"] = "Cancelling download…"
        return jsonify({"ok": True})
    with _load_lock:
        load_active = bool(_load_state["active"])
    if load_active:
        _stop_server_process()
        return jsonify({"ok": True})
    return jsonify({"ok": True})


@llamaccp_api.get("/binary/status")
def api_binary_status():
    return jsonify({"ok": True, **_binary_status_snapshot()})


@llamaccp_api.post("/binary/check")
def api_binary_check():
    data = request.get_json(silent=True) or {}
    variant = (data.get("variant") or "auto").strip()
    try:
        rel = _fetch_latest_llamacpp_release(variant)
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Failed to check llama.cpp releases: {exc}"}), 502
    ver = _read_bin_version()
    installed_tag = ver.get("tag", "")
    update_available = bool(rel["tag"] and rel["tag"] != installed_tag)
    return jsonify({
        "ok": True,
        "installed_tag": installed_tag,
        "installed_variant": ver.get("variant", ""),
        "latest_tag": rel["tag"],
        "latest_variant": rel["variant"],
        "update_available": update_available,
        "release_url": rel["release_url"],
        "total_size": sum(a["size"] for a in rel["assets"]),
        "gpu": rel["gpu"],
    })


@llamaccp_api.post("/binary/install")
def api_binary_install():
    data = request.get_json(silent=True) or {}
    variant = (data.get("variant") or "auto").strip()
    ok, msg = start_binary_install(variant)
    if not ok:
        return jsonify({"ok": False, "error": msg}), 409
    return jsonify({"ok": True, "message": msg, "binary": _binary_status_snapshot()})


@llamaccp_api.get("/settings")
def api_get_settings():
    cfg = load_settings()
    return jsonify({
        "ok": True,
        "models_dir": get_models_dir(),
        "secondary_models_dir": get_secondary_models_dir(),
        "ollama_models_dir": get_ollama_models_dir(),
        "config_dir": get_config_dir(),
        "llama_server_bin": cfg.get("llama_server_bin", ""),
        "resolved_llama_server_bin": resolve_llama_server_bin(cfg),
        "api_key_set": bool(cfg.get("api_key")),
        "hf_token_set": bool(_resolve_hf_token(cfg)),
        "default_options": cfg.get("default_options", DEFAULT_OPTIONS),
        "openai_endpoints": _openai_base_urls(),
    })


@llamaccp_api.get("/hf-token")
def api_get_hf_token():
    return jsonify({"ok": True, "configured": bool(_resolve_hf_token())})


@llamaccp_api.post("/hf-token")
def api_post_hf_token():
    data = request.get_json(silent=True) or {}
    token = str(data.get("token") or "").strip()
    cfg = save_settings({"hf_token": token})
    return jsonify({"ok": True, "configured": bool(cfg.get("hf_token"))})


@llamaccp_api.put("/settings")
def api_put_settings():
    data = request.get_json(silent=True) or {}
    updates = {}
    if "llama_server_bin" in data:
        updates["llama_server_bin"] = data["llama_server_bin"]
    if "extensions_dir" in data:
        updates["extensions_dir"] = data["extensions_dir"]
    if data.get("clear_api_key"):
        updates["api_key"] = ""
    elif "api_key" in data and str(data["api_key"]).strip():
        updates["api_key"] = data["api_key"]
    if data.get("clear_hf_token"):
        updates["hf_token"] = ""
    elif "hf_token" in data and str(data["hf_token"]).strip():
        updates["hf_token"] = data["hf_token"]
    if isinstance(data.get("default_options"), dict):
        updates["default_options"] = data["default_options"]
    cfg = save_settings(updates)
    return jsonify({
        "ok": True,
        "models_dir": get_models_dir(),
        "secondary_models_dir": get_secondary_models_dir(),
        "ollama_models_dir": get_ollama_models_dir(),
        "config_dir": get_config_dir(),
        "extensions_dir": get_extensions_dir(),
        "llama_server_bin": cfg.get("llama_server_bin", ""),
        "resolved_llama_server_bin": resolve_llama_server_bin(cfg),
        "api_key_set": bool(cfg.get("api_key")),
        "hf_token_set": bool(cfg.get("hf_token")),
        "default_options": cfg.get("default_options", DEFAULT_OPTIONS),
        "openai_endpoints": _openai_base_urls(),
    })


def _extension_manifest():
    path = os.path.join(get_extensions_dir(), "extensions.json")
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {"skills": [], "mcp": []}
    except (OSError, ValueError):
        return {"skills": [], "mcp": []}


@llamaccp_api.get("/extensions")
def api_extensions():
    return jsonify({"ok": True, **_extension_manifest(), "directory": get_extensions_dir()})


@llamaccp_api.get("/skills/directory")
def api_skill_directory():
    query = str(request.args.get("q") or "").strip().lower()
    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1
    try:
        limit = min(48, max(1, int(request.args.get("limit", "24"))))
    except ValueError:
        limit = 24
    try:
        response = requests.get("https://api.github.com/repos/NVIDIA/skills/git/trees/main", params={"recursive": "1"}, headers={"Accept": "application/vnd.github+json"}, timeout=30)
        response.raise_for_status()
        tree = response.json().get("tree", [])
        skill_files = [item.get("path", "") for item in tree if item.get("type") == "blob" and item.get("path", "").endswith("/SKILL.md")]
        skills = []
        for skill_file in skill_files:
            if "/skills/" not in skill_file:
                continue
            name = skill_file.rsplit("/", 1)[0].rsplit("/", 1)[-1]
            if query and query not in name.lower():
                continue
            skills.append({"name": name, "repository": "NVIDIA/skills", "path": skill_file.rsplit("/", 1)[0], "skill_file": skill_file})
        skills.sort(key=lambda item: item["name"].casefold())
        total = len(skills)
        filtered = skills[(page - 1) * limit:page * limit]
        def describe(item):
            name = item["name"]
            path = item["path"]
            desc = "Official NVIDIA Agentic Skill"
            try:
                raw = requests.get(f"https://raw.githubusercontent.com/NVIDIA/skills/main/{item['skill_file']}", timeout=12)
                if raw.ok:
                    match = re.search(r"(?ms)^description:\s*(?:[|>]\s*\n)?(.*?)(?=^\w[\w-]*:\s|^---\s*$)", raw.text)
                    if match:
                        lines = [line.strip().strip("\"'") for line in match.group(1).splitlines() if line.strip()]
                        if lines: desc = " ".join(lines)[:500]
            except Exception:
                pass
            return {"name": name, "repository": "NVIDIA/skills", "path": path, "description": desc, "url": "https://build.nvidia.com/agentic-tools/skills", "verified": True}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            entries = list(pool.map(describe, filtered))
        return jsonify({"skills": entries, "total": total, "page": page, "limit": limit, "hasMore": page * limit < total, "source": "NVIDIA Agentic Tools"})
    except Exception as exc:
        return jsonify({"error": f"NVIDIA skills catalog request failed: {exc}"}), 502


@llamaccp_api.get("/mcp/directory")
def api_mcp_directory():
    query = str(request.args.get("q") or "").strip()
    try:
        limit = min(50, max(1, int(request.args.get("limit", "12"))))
    except ValueError:
        limit = 12
    params = {"limit": limit, "version": "latest"}
    if query:
        if len(query) < 3:
            return jsonify({"error": "Search terms must contain at least three characters."}), 400
        params["search"] = query
    cursor = str(request.args.get("cursor") or "").strip()
    if cursor:
        params["cursor"] = cursor
    try:
        response = requests.get(
            "https://registry.modelcontextprotocol.io/v0.1/servers",
            params=params,
            headers={"Accept": "application/json"},
            timeout=20,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("servers", []) if isinstance(payload, dict) else []
        servers = []
        for row in rows:
            server = row.get("server", row)
            if not isinstance(server, dict):
                continue
            metadata = row.get("_meta", {}).get("io.modelcontextprotocol.registry/official", {})
            if metadata.get("status") not in (None, "active"):
                continue
            servers.append({
                "name": server.get("name", "Unknown MCP server"),
                "description": server.get("description", ""),
                "version": server.get("version", ""),
                "website": server.get("websiteUrl", ""),
                "repository": (server.get("repository") or {}).get("url", "") if isinstance(server.get("repository"), dict) else "",
                "packages": server.get("packages", []),
                "remotes": server.get("remotes", []),
                "status": metadata.get("status", "active"),
            })
        page_meta = payload.get("metadata", {}) if isinstance(payload, dict) else {}
        return jsonify({
            "servers": servers,
            "nextCursor": page_meta.get("nextCursor"),
            "total": page_meta.get("count"),
            "source": "Official MCP Registry",
        })
    except Exception as exc:
        return jsonify({"error": f"Official MCP Registry request failed: {exc}"}), 502


def _clean_pending_skill_installs() -> None:
    expired_before = time.time() - 1800
    with _pending_skill_installs_lock:
        expired = [key for key, value in _pending_skill_installs.items() if value["created_at"] < expired_before]
        for key in expired:
            stage = _pending_skill_installs.pop(key, {}).get("stage")
            if stage:
                shutil.rmtree(stage, ignore_errors=True)


def _stage_github_skill(repo: str, skill_path: str) -> tuple[str, list[str]]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
        raise ValueError("Enter a GitHub owner/repository")
    if skill_path and (skill_path.startswith("/") or any(part in (".", "..") for part in skill_path.split("/"))):
        raise ValueError("Skill folder path is invalid")
    extensions_dir = get_extensions_dir()
    os.makedirs(extensions_dir, exist_ok=True)
    stage = tempfile.mkdtemp(prefix=".pending-skill-review-", dir=extensions_dir)
    files: list[str] = []
    downloaded_bytes = 0
    started_at = time.monotonic()
    queue = [skill_path]
    try:
        while queue:
            if time.monotonic() - started_at > 300:
                raise ValueError("Skill download exceeded the five-minute staging limit")
            current = queue.pop(0)
            endpoint = f"https://api.github.com/repos/{repo}/contents/"
            if current:
                endpoint += quote(current, safe="/")
            response = requests.get(endpoint, timeout=20, headers={"Accept": "application/vnd.github+json"})
            response.raise_for_status()
            items = response.json()
            if isinstance(items, dict):
                items = [items]
            for item in items:
                if time.monotonic() - started_at > 300:
                    raise ValueError("Skill download exceeded the five-minute staging limit")
                kind = item.get("type")
                remote_path = str(item.get("path") or "")
                if kind == "dir":
                    queue.append(remote_path)
                    continue
                if kind != "file":
                    continue
                relative = remote_path[len(skill_path):].lstrip("/") if skill_path else remote_path
                if not relative or os.path.isabs(relative) or any(part in (".", "..") for part in relative.split("/")):
                    continue
                if len(files) >= 500:
                    raise ValueError("Skill has more than 500 files; refusing to stage it")
                download_url = str(item.get("download_url") or "")
                if not download_url.startswith("https://raw.githubusercontent.com/"):
                    raise ValueError("GitHub returned an unsupported file download URL")
                content_response = requests.get(download_url, timeout=30, stream=True)
                content_response.raise_for_status()
                output = os.path.join(stage, *relative.split("/"))
                os.makedirs(os.path.dirname(output), exist_ok=True)
                with open(output, "wb") as handle:
                    for chunk in content_response.iter_content(1024 * 64):
                        if not chunk:
                            continue
                        downloaded_bytes += len(chunk)
                        if downloaded_bytes > 50 * 1024 * 1024:
                            raise ValueError("Skill is larger than 50 MiB; refusing to stage it")
                        handle.write(chunk)
                files.append(relative)
        if not files or not any(os.path.basename(path).lower() == "skill.md" for path in files):
            raise ValueError("The selected GitHub folder does not contain a SKILL.md")
        return stage, files
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


@llamaccp_api.post("/skills/prepare-install")
def api_prepare_skill_install():
    data = request.get_json(silent=True) or {}
    repo = str(data.get("repo") or "").strip().removeprefix("https://github.com/").removesuffix(".git").strip("/")
    skill_path = str(data.get("path") or "").strip("/")
    skill_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(data.get("name") or repo.split("/")[-1])).strip("-.")
    if not skill_name:
        return jsonify({"ok": False, "error": "Enter a skill name"}), 400
    executable = shutil.which("skillspector")
    if not executable:
        return jsonify({"ok": False, "error": "SkillSpector is not installed. Update or install Llamaccp to install its scanner dependency."}), 503
    stage = None
    try:
        _clean_pending_skill_installs()
        stage, files = _stage_github_skill(repo, skill_path)
        result = subprocess.run([executable, "scan", stage, "--format", "json", "--no-llm"], capture_output=True, text=True, timeout=240, check=False)
        try:
            report = json.loads(result.stdout.strip())
        except (ValueError, TypeError):
            report = None
        if not isinstance(report, dict) or not report.get("execution_successful"):
            detail = result.stderr.strip() or result.stdout.strip() or "SkillSpector could not complete the scan."
            return jsonify({"ok": False, "error": detail[:4000], "scan_exit_code": result.returncode}), 422
        scan_id = uuid.uuid4().hex
        with _pending_skill_installs_lock:
            _pending_skill_installs[scan_id] = {
                "stage": stage,
                "created_at": time.time(),
                "repo": repo,
                "path": skill_path,
                "name": skill_name,
                "files": files,
                "report": report,
            }
        stage = None
        return jsonify({"ok": True, "scan_id": scan_id, "result": report})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502
    finally:
        if stage:
            shutil.rmtree(stage, ignore_errors=True)


@llamaccp_api.post("/skills/cancel-install")
def api_cancel_skill_install():
    data = request.get_json(silent=True) or {}
    scan_id = str(data.get("scan_id") or "")
    with _pending_skill_installs_lock:
        pending = _pending_skill_installs.pop(scan_id, None)
    if pending:
        shutil.rmtree(pending["stage"], ignore_errors=True)
    return jsonify({"ok": True})


@llamaccp_api.post("/skills/scan")
def api_scan_skill():
    data = request.get_json(silent=True) or {}
    url = str(data.get("url") or "").strip()
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:\.git)?/?", url):
        return jsonify({"ok": False, "error": "Enter a public GitHub URL for a skill"}), 400
    try:
        executable = shutil.which("skillspector")
        if not executable:
            return jsonify({"ok": False, "error": "SkillSpector is not installed in the Llamaccp environment. Install it from NVIDIA/SkillSpector and retry."}), 503
        result = subprocess.run([executable, "scan", url, "--format", "json", "--no-llm"], capture_output=True, text=True, timeout=180, check=False)
        report = result.stdout.strip() or result.stderr.strip()
        try: report = json.loads(report)
        except (ValueError, TypeError): pass
        scan_completed = isinstance(report, dict) and bool(report.get("execution_successful"))
        return jsonify({"ok": scan_completed, "scan_completed": scan_completed, "risk_exit_code": result.returncode, "result": report}), (200 if scan_completed else 422)
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 502


@llamaccp_api.put("/extensions")
def api_save_extensions():
    data = request.get_json(silent=True) or {}
    manifest = _extension_manifest()
    for key in ("skills", "mcp"):
        if isinstance(data.get(key), list):
            manifest[key] = data[key]
    with open(os.path.join(get_extensions_dir(), "extensions.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return jsonify({"ok": True, **manifest, "directory": get_extensions_dir()})


@llamaccp_api.post("/skills/install")
def api_install_skill():
    data = request.get_json(silent=True) or {}
    scan_id = str(data.get("scan_id") or "")
    if not scan_id:
        return jsonify({"ok": False, "error": "Scan this skill and approve its report before installing."}), 400
    with _pending_skill_installs_lock:
        pending = _pending_skill_installs.pop(scan_id, None)
    if not pending or pending["created_at"] < time.time() - 1800:
        if pending:
            shutil.rmtree(pending["stage"], ignore_errors=True)
        return jsonify({"ok": False, "error": "This scan approval expired. Scan the skill again before installing."}), 410
    skill = pending["name"]
    repo = pending["repo"]
    skill_path = pending["path"]
    target = os.path.join(get_extensions_dir(), "skills", skill)
    backup = target + ".previous-" + scan_id
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target):
            os.replace(target, backup)
        os.replace(pending["stage"], target)
        manifest = _extension_manifest(); manifest["skills"] = [x for x in manifest.get("skills", []) if x.get("name") != skill]
        manifest["skills"].append({"name": skill, "repo": repo, "path": skill_path, "files": pending["files"], "enabled": True})
        with open(os.path.join(get_extensions_dir(), "extensions.json"), "w", encoding="utf-8") as handle: json.dump(manifest, handle, indent=2)
        shutil.rmtree(backup, ignore_errors=True)
        return jsonify({"ok": True, "skill": manifest["skills"][-1]})
    except Exception as exc:
        if os.path.exists(backup):
            shutil.rmtree(target, ignore_errors=True)
            os.replace(backup, target)
        elif not os.path.exists(pending["stage"]):
            shutil.rmtree(target, ignore_errors=True)
        shutil.rmtree(pending["stage"], ignore_errors=True)
        return jsonify({"ok": False, "error": str(exc)}), 400


@llamaccp_api.post("/connect-assistant")
def api_connect_assistant():
    if not _core_is_admin():
        return jsonify({"ok": False, "error": "Administrator privileges required"}), 403
    srv = _server_health_snapshot()
    model_name = (srv.get("model") or {}).get("name") or ""
    if not model_name:
        return jsonify({"ok": False, "error": "Load a model first before connecting the assistant"}), 400
    try:
        from sdcodex import assistant as core_assistant
        cfg = load_settings()
        payload = {
            "baseUrl": "http://127.0.0.1:5000/llamaccp/v1",
            "model": model_name,
        }
        api_key = (cfg.get("api_key") or os.environ.get("LLAMACPP_API_KEY") or "").strip()
        if api_key:
            payload["apiKey"] = api_key
        saved = core_assistant.save_assistant_settings(payload, clear_key=not bool(api_key))
        return jsonify({"ok": True, "assistant": saved})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


# --------------------------------------------------------------------------- #
#  Local Models & Model Cards
# --------------------------------------------------------------------------- #

@llamaccp_api.get("/models/favorites")
def api_get_model_favorites():
    cfg = load_settings()
    favorites = cfg.get("model_favorites")
    return jsonify({
        "ok": True,
        "favorites": favorites if isinstance(favorites, list) else [],
        "configured": isinstance(favorites, list),
    })


@llamaccp_api.put("/models/favorites")
def api_put_model_favorites():
    data = request.get_json(silent=True) or {}
    favorites = data.get("favorites")
    if not isinstance(favorites, list):
        return jsonify({"ok": False, "error": "favorites must be a list"}), 400
    cfg = save_settings({"model_favorites": favorites})
    return jsonify({"ok": True, "favorites": cfg.get("model_favorites", [])})


@llamaccp_api.get("/models/local")
def api_local_models():
    return jsonify({
        "ok": True,
        "models_dir": get_models_dir(),
        "secondary_models_dir": get_secondary_models_dir(),
        "ollama_models_dir": get_ollama_models_dir(),
        "models": _list_local_models(),
    })


@llamaccp_api.get("/models/local/card")
def api_local_model_card():
    rel = (request.args.get("path") or "").strip()
    if not rel:
        return jsonify({"ok": False, "error": "path is required"}), 400
    root, full = _resolve_model_path(rel)
    if not full or not root:
        return jsonify({"ok": False, "error": "Model file not found"}), 404
    card = _read_sidecar_card(full) or {}
    ollama_disp = ""
    ollama_hf_repo = ""
    if rel.startswith("@ollama/"):
        ollama_disp, _, ollama_hf_repo = _ollama_display_info(rel[len("@ollama/"):])
    repo_id = card.get("repo_id") or ollama_hf_repo or _hf_cache_repo_from_path(rel)
    readme = card.get("readme", "")
    if not readme:
        sub_dir = os.path.dirname(rel[len("@secondary/"):] if rel.startswith("@secondary/") else rel)
        for cand_dir in (os.path.join(root, sub_dir), os.path.dirname(full)):
            local_readme = os.path.join(cand_dir, "README.md")
            if os.path.isfile(local_readme):
                try:
                    with open(local_readme, encoding="utf-8", errors="replace") as f:
                        readme = f.read()
                    break
                except OSError:
                    pass
    if repo_id and not readme:
        try:
            r = requests.get(f"{HF_ENDPOINT}/{repo_id}/raw/main/README.md", headers=_hf_headers(), timeout=10)
            if r.ok:
                readme = r.text
        except Exception:
            pass
    if not readme and ollama_disp:
        readme = f"# {ollama_disp}\n\n- **Source**: Ollama local store (`{rel}`)\n- **Blob**: `{os.path.basename(full)}`\n"
    return jsonify({
        "ok": True,
        "name": ollama_disp or os.path.basename(full),
        "rel_path": rel.replace("\\", "/"),
        "repo_id": repo_id or (f"ollama/{ollama_disp}" if ollama_disp else ""),
        "readme": readme,
        "meta": {k: v for k, v in card.items() if k != "readme"},
    })


@llamaccp_api.delete("/models/local")
def api_delete_local_model():
    data = request.get_json(silent=True) or {}
    rel = (data.get("path") or request.args.get("path") or "").strip()
    if not rel:
        return jsonify({"ok": False, "error": "path is required"}), 400
    _, full = _resolve_model_path(rel)
    if not full:
        return jsonify({"ok": False, "error": "Model file not found"}), 404

    srv = _server_health_snapshot()
    if srv["running"] and srv["model"] and srv["model"].get("rel_path") == rel.replace("\\", "/"):
        _stop_server_process()

    if rel.startswith("@ollama/"):
        ollama_root = get_ollama_models_dir()
        manifests_root = os.path.abspath(os.path.join(ollama_root, "manifests"))
        manifest_path = os.path.abspath(os.path.join(manifests_root, rel[len("@ollama/"):]))
        if os.path.commonpath((manifests_root, manifest_path)) == manifests_root and os.path.isfile(manifest_path):
            os.remove(manifest_path)
            return jsonify({"ok": True})
    os.remove(full)
    return jsonify({"ok": True})


def _clean_model_query(filename: str, rel_path: str) -> str:
    stem = os.path.splitext(filename)[0]
    m = _SPLIT_SHARD_RE.match(filename)
    if m:
        stem = m.group("stem")
    # Strip trailing/embedded quant tokens like -Q4_K_M, .Q8_0, -IQ4_XS, -F16
    cleaned = re.sub(
        r"[._-](?:(?:IQ|Q)\d+_[A-Z0-9_]+|F16|F32|BF16|Q8_0|Q4_0|Q4_1|Q5_0|Q5_1)$",
        "",
        stem,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"[._-]+gguf$", "", cleaned, flags=re.IGNORECASE).strip("._- ")
    if len(cleaned) >= 4:
        return cleaned
    parent = os.path.basename(os.path.dirname(rel_path))
    return parent or stem


def _fetch_hf_card_payload(repo_id: str, headers: dict[str, str]) -> dict | None:
    try:
        info_res = requests.get(f"{HF_ENDPOINT}/api/models/{repo_id}", headers=headers, timeout=10)
        if not info_res.ok:
            return None
        info = info_res.json()
    except Exception:
        return None

    readme = ""
    try:
        rm_res = requests.get(f"{HF_ENDPOINT}/{repo_id}/raw/main/README.md", headers=headers, timeout=10)
        if rm_res.ok:
            readme = rm_res.text
    except Exception:
        pass

    return {
        "repo_id": repo_id,
        "author": info.get("author") or (repo_id.split("/", 1)[0] if "/" in repo_id else ""),
        "downloads": info.get("downloads", 0),
        "likes": info.get("likes", 0),
        "tags": info.get("tags") or [],
        "pipeline_tag": info.get("pipeline_tag", ""),
        "readme": readme,
        "siblings": [s.get("rfilename", "") for s in (info.get("siblings") or []) if s.get("rfilename")],
    }


def _match_hf_repo_for_local(rel_path: str, headers: dict[str, str], explicit_repo: str = "") -> dict | None:
    if explicit_repo:
        payload = _fetch_hf_card_payload(explicit_repo, headers)
        if payload:
            payload.pop("siblings", None)
        return payload

    # 0. If inside a HuggingFace hub cache (models--owner--repo) or Ollama hf.co manifest, try that repo directly.
    if rel_path.startswith("@ollama/"):
        disp_name, _, ollama_hf = _ollama_display_info(rel_path[len("@ollama/"):])
        cache_repo = ollama_hf
        if not cache_repo:
            rel_path = disp_name.split(":", 1)[0]
    else:
        cache_repo = _hf_cache_repo_from_path(rel_path)
    if cache_repo:
        payload = _fetch_hf_card_payload(cache_repo, headers)
        if payload:
            payload.pop("siblings", None)
            return payload

    parts = [p for p in rel_path.replace("\\", "/").split("/") if p]
    fname = parts[-1] if parts else rel_path

    # 1. If stored under <owner>/<repo>/file.gguf, try that repo directly first.
    if len(parts) >= 3:
        cand_repo = f"{parts[0]}/{parts[1]}"
        payload = _fetch_hf_card_payload(cand_repo, headers)
        if payload:
            payload.pop("siblings", None)
            return payload

    # 2. Search HuggingFace GGUF models using cleaned filename/folder query.
    query = _clean_model_query(fname, rel_path)
    try:
        r = requests.get(
            f"{HF_ENDPOINT}/api/models",
            params={"filter": "gguf", "search": query, "sort": "downloads", "direction": "-1", "limit": 8},
            headers=headers,
            timeout=12,
        )
        if not r.ok:
            return None
        candidates = r.json()
    except Exception:
        return None

    if not isinstance(candidates, list) or not candidates:
        return None

    fname_low = fname.lower()
    query_low = query.lower()
    best_payload = None

    # Prefer a repo that actually contains the exact GGUF filename in its siblings.
    for item in candidates[:5]:
        repo_id = item.get("id") or item.get("modelId") or ""
        if not repo_id:
            continue
        payload = _fetch_hf_card_payload(repo_id, headers)
        if not payload:
            continue
        sibs = [s.lower() for s in payload.pop("siblings", [])]
        if any(s == fname_low or s.endswith("/" + fname_low) for s in sibs):
            return payload
        if best_payload is None:
            best_payload = payload

    # Fallback: if the top candidate's repo name closely matches the query, use it.
    if best_payload:
        repo_name = best_payload["repo_id"].split("/", 1)[-1].lower()
        if query_low in repo_name or repo_name.replace("-gguf", "") in query_low:
            return best_payload
    return best_payload


def _write_sidecar_card(model_abs_path: str, payload: dict) -> str:
    stem = os.path.splitext(model_abs_path)[0]
    sidecar_path = f"{stem}.llamaccp.json"
    with open(sidecar_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return sidecar_path


@llamaccp_api.post("/models/local/scan")
def api_scan_local_models():
    data = request.get_json(silent=True) or {}
    force = bool(data.get("force", False))
    headers = _hf_headers()
    models = _list_local_models()

    matched = 0
    skipped = 0
    unmatched = 0
    for item in models:
        rel = item["rel_path"]
        _, full = _resolve_model_path(rel)
        if not full:
            continue
        existing = _read_sidecar_card(full) or {}
        if not force and existing.get("repo_id") and existing.get("readme"):
            skipped += 1
            continue
        lookup_rel = rel[len("@secondary/"):] if rel.startswith("@secondary/") else rel
        payload = _match_hf_repo_for_local(lookup_rel, headers)
        if payload:
            try:
                _write_sidecar_card(full, payload)
            except OSError as exc:
                logger.warning("Could not write sidecar card for %s: %s", full, exc)
            matched += 1
        else:
            unmatched += 1

    return jsonify({
        "ok": True,
        "scanned": len(models),
        "matched": matched,
        "skipped": skipped,
        "unmatched": unmatched,
        "models": _list_local_models(),
    })


@llamaccp_api.post("/models/local/match")
def api_match_local_model():
    data = request.get_json(silent=True) or {}
    rel = (data.get("path") or "").strip()
    explicit_repo = (data.get("repo_id") or "").strip()
    if not rel:
        return jsonify({"ok": False, "error": "path is required"}), 400
    _, full = _resolve_model_path(rel)
    if not full:
        return jsonify({"ok": False, "error": "Model file not found"}), 404

    payload = _match_hf_repo_for_local(rel, _hf_headers(), explicit_repo=explicit_repo)
    if not payload:
        return jsonify({"ok": False, "error": "Could not match a HuggingFace repository for this model"}), 404
    _write_sidecar_card(full, payload)
    return jsonify({
        "ok": True,
        "repo_id": payload.get("repo_id", ""),
        "readme": payload.get("readme", ""),
        "meta": {k: v for k, v in payload.items() if k != "readme"},
    })


# --------------------------------------------------------------------------- #
#  HuggingFace Hub Search, Model Card & Download
# --------------------------------------------------------------------------- #

@llamaccp_api.get("/hf/search")
def api_hf_search():
    q = (request.args.get("q") or "").strip()
    sort = (request.args.get("sort") or "downloads").strip()
    if sort not in ("downloads", "likes", "lastModified", "trendingScore"):
        sort = "downloads"
    try:
        limit = max(1, min(50, int(request.args.get("limit", 24))))
    except ValueError:
        limit = 24

    params = {
        "filter": "gguf",
        "sort": sort,
        "direction": "-1",
        "limit": limit,
    }
    if q:
        params["search"] = q

    try:
        r = requests.get(f"{HF_ENDPOINT}/api/models", params=params, headers=_hf_headers(), timeout=15)
        r.raise_for_status()
        raw = r.json()
    except Exception as exc:
        return jsonify({"ok": False, "error": f"HuggingFace search failed: {exc}"}), 502

    models = []
    for item in raw if isinstance(raw, list) else []:
        repo_id = item.get("id") or item.get("modelId") or ""
        if not repo_id:
            continue
        models.append({
            "id": repo_id,
            "author": repo_id.split("/", 1)[0] if "/" in repo_id else "",
            "name": repo_id.split("/", 1)[-1],
            "downloads": item.get("downloads", 0),
            "likes": item.get("likes", 0),
            "lastModified": item.get("lastModified", ""),
            "tags": (item.get("tags") or [])[:10],
            "pipeline_tag": item.get("pipeline_tag", ""),
            "private": bool(item.get("private", False)),
        })
    return jsonify({"ok": True, "models": models})


@llamaccp_api.get("/hf/model/<path:repo_id>")
def api_hf_model_detail(repo_id: str):
    if "/" not in repo_id or ".." in repo_id:
        return jsonify({"ok": False, "error": "Invalid HuggingFace repository id"}), 400
    headers = _hf_headers()
    try:
        info_res = requests.get(f"{HF_ENDPOINT}/api/models/{repo_id}", headers=headers, timeout=15)
        if info_res.status_code == 404:
            return jsonify({"ok": False, "error": f"Repository '{repo_id}' not found"}), 404
        info_res.raise_for_status()
        info = info_res.json()
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Failed to fetch model info: {exc}"}), 502

    files = []
    try:
        tree_res = requests.get(f"{HF_ENDPOINT}/api/models/{repo_id}/tree/main", headers=headers, timeout=15)
        if tree_res.ok:
            for entry in tree_res.json():
                if entry.get("type") == "file" and str(entry.get("path", "")).lower().endswith(".gguf"):
                    fname = entry["path"]
                    files.append({
                        "filename": fname,
                        "size": entry.get("size") or (entry.get("lfs") or {}).get("size") or 0,
                        "quant": _extract_quant(fname),
                    })
    except Exception:
        pass

    if not files:
        for sib in info.get("siblings") or []:
            fname = sib.get("rfilename") or ""
            if fname.lower().endswith(".gguf"):
                files.append({
                    "filename": fname,
                    "size": sib.get("size") or (sib.get("lfs") or {}).get("size") or 0,
                    "quant": _extract_quant(fname),
                })

    readme = ""
    try:
        rm_res = requests.get(f"{HF_ENDPOINT}/{repo_id}/raw/main/README.md", headers=headers, timeout=12)
        if rm_res.ok:
            readme = rm_res.text
    except Exception:
        pass

    return jsonify({
        "ok": True,
        "id": repo_id,
        "author": info.get("author") or repo_id.split("/", 1)[0],
        "downloads": info.get("downloads", 0),
        "likes": info.get("likes", 0),
        "lastModified": info.get("lastModified", ""),
        "tags": info.get("tags") or [],
        "cardData": info.get("cardData") or {},
        "files": sorted(files, key=lambda f: f["filename"]),
        "readme": readme,
    })


@llamaccp_api.post("/hf/download")
def api_hf_download():
    data = request.get_json(silent=True) or {}
    repo_id = (data.get("repo_id") or "").strip()
    filename = (data.get("filename") or "").strip().lstrip("/")
    if not repo_id or "/" not in repo_id or ".." in repo_id:
        return jsonify({"ok": False, "error": "Valid repo_id is required"}), 400
    if not filename or ".." in filename or not filename.lower().endswith(".gguf"):
        return jsonify({"ok": False, "error": "Valid .gguf filename is required"}), 400

    with _dl_lock:
        if _dl_state["active"]:
            return jsonify({"ok": False, "error": "A download is already in progress"}), 409
        _dl_cancel.clear()
        _dl_state.update({
            "active": True,
            "state": "running",
            "repo_id": repo_id,
            "filename": filename,
            "current": 0,
            "total": 0,
            "speed_bps": 0,
            "detail": f"Starting {filename}",
            "message": "",
            "started_at": time.time(),
            "error": "",
        })

    def _run_download():
        root = os.path.realpath(get_models_dir())
        safe_repo = os.path.join(*[p for p in repo_id.split("/") if p and p not in (".", "..")])
        target_dir = os.path.realpath(os.path.join(root, safe_repo))
        target_path = os.path.realpath(os.path.join(target_dir, filename))
        if os.path.commonpath((root, target_path)) != root:
            with _dl_lock:
                _dl_state.update({"active": False, "state": "error", "error": "Invalid target path"})
            return

        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        part_path = target_path + ".part"
        url = f"{HF_ENDPOINT}/{repo_id}/resolve/main/{quote(filename, safe='/')}"
        headers = _hf_headers()

        try:
            # Save model card sidecar alongside the GGUF so Local Models shows it offline.
            card_path = os.path.join(target_dir, "llamaccp-card.json")
            if not os.path.isfile(card_path):
                readme = ""
                try:
                    rm = requests.get(f"{HF_ENDPOINT}/{repo_id}/raw/main/README.md", headers=headers, timeout=10)
                    if rm.ok:
                        readme = rm.text
                except Exception:
                    pass
                with open(card_path, "w", encoding="utf-8") as cf:
                    json.dump({"repo_id": repo_id, "readme": readme}, cf, indent=2)

            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length") or 0)
                with _dl_lock:
                    _dl_state["total"] = total

                done = 0
                t0 = time.monotonic()
                with open(part_path, "wb") as out:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if _dl_cancel.is_set():
                            raise InterruptedError("Download cancelled")
                        if not chunk:
                            continue
                        out.write(chunk)
                        done += len(chunk)
                        elapsed = max(0.1, time.monotonic() - t0)
                        with _dl_lock:
                            _dl_state["current"] = done
                            _dl_state["speed_bps"] = int(done / elapsed)

            os.replace(part_path, target_path)
            with _dl_lock:
                _dl_state.update({
                    "active": False,
                    "state": "completed",
                    "message": f"Downloaded {filename}",
                })
        except InterruptedError:
            try:
                if os.path.exists(part_path):
                    os.remove(part_path)
            except OSError:
                pass
            with _dl_lock:
                _dl_state.update({"active": False, "state": "cancelled", "message": "Download cancelled"})
        except Exception as exc:
            try:
                if os.path.exists(part_path):
                    os.remove(part_path)
            except OSError:
                pass
            with _dl_lock:
                _dl_state.update({
                    "active": False,
                    "state": "error",
                    "error": str(exc),
                    "message": f"Download failed: {exc}",
                })

    threading.Thread(target=_run_download, daemon=True, name="llamaccp-hf-download").start()
    return jsonify({"ok": True, "repo_id": repo_id, "filename": filename})


@llamaccp_api.get("/downloads/status")
def api_download_status():
    with _dl_lock:
        return jsonify({"ok": True, **_dl_state})


@llamaccp_api.post("/downloads/cancel")
def api_download_cancel():
    _dl_cancel.set()
    return jsonify({"ok": True})


# --------------------------------------------------------------------------- #
#  llama.cpp Server Lifecycle
# --------------------------------------------------------------------------- #

def _ensure_libgomp(extra_dirs: list[str] | None = None) -> bool:
    """Install libgomp1 on Debian/Ubuntu containers if missing (needed by llama.cpp)."""
    if ctypes.util.find_library("gomp"):
        return True
    candidates = [
        "/usr/lib/x86_64-linux-gnu/libgomp.so.1",
        "/usr/lib/aarch64-linux-gnu/libgomp.so.1",
        "/usr/lib/libgomp.so.1",
    ]
    for d in extra_dirs or []:
        if d:
            candidates.append(os.path.join(d, "libgomp.so.1"))
    if any(os.path.exists(p) for p in candidates):
        return True
    if hasattr(os, "geteuid") and os.geteuid() == 0 and shutil.which("apt-get"):
        try:
            res = subprocess.run(
                ["sh", "-c", "apt-get update -qq && apt-get install -y -qq --no-install-recommends libgomp1"],
                capture_output=True, text=True, timeout=60,
            )
            if res.returncode == 0:
                return True
        except Exception as exc:
            logger.warning("Failed to auto-install libgomp1: %s", exc)
    return False


@llamaccp_api.post("/server/load")
def api_server_load():
    global _server_proc, _server_port, _server_model, _server_options, _server_started_at
    data = request.get_json(silent=True) or {}
    rel_path = (data.get("model_path") or "").strip()
    if not rel_path:
        return jsonify({"ok": False, "error": "model_path is required"}), 400

    _, full_model = _resolve_model_path(rel_path)
    if not full_model:
        return jsonify({"ok": False, "error": "Selected model file does not exist"}), 404

    cfg = load_settings()
    bin_path = resolve_llama_server_bin(cfg)
    if not bin_path:
        return jsonify({
            "ok": False,
            "error": "llama-server binary not found. Set its path in Llamaccp Settings.",
        }), 400

    opts = {**cfg.get("default_options", DEFAULT_OPTIONS)}
    if isinstance(data.get("options"), dict):
        opts.update(data["options"])

    mmproj_path = str(data.get("mmproj_path") or opts.pop("mmproj_path", "") or "").strip()
    full_mmproj = None
    if mmproj_path:
        _, full_mmproj = _resolve_model_path(mmproj_path)
        if not full_mmproj:
            return jsonify({"ok": False, "error": "Selected mmproj file does not exist"}), 404

    _stop_server_process()
    bind_host, port = _configured_server_bind()
    if rel_path.startswith("@ollama/"):
        alias = _ollama_display_info(rel_path[len("@ollama/"):])[0]
    else:
        alias = os.path.splitext(os.path.basename(full_model))[0]

    cmd = [
        bin_path,
        "-m", full_model,
        "--host", bind_host,
        "--port", str(port),
        "--alias", alias,
        "-c", str(int(opts.get("ctx_size") or 8192)),
        "-ngl", str(int(opts.get("n_gpu_layers") if opts.get("n_gpu_layers") is not None else 99)),
        "-b", str(int(opts.get("batch_size") or 2048)),
        "-ub", str(int(opts.get("ubatch_size") or 512)),
        "-np", str(max(1, int(opts.get("parallel") or 1))),
    ]
    threads = int(opts.get("threads") or 0)
    if threads > 0:
        cmd.extend(["-t", str(threads)])
    n_predict = int(opts.get("n_predict") if opts.get("n_predict") is not None else -1)
    if n_predict != -1:
        cmd.extend(["-n", str(n_predict)])
    if opts.get("flash_attn", True):
        cmd.extend(["-fa", "on"])
    else:
        cmd.extend(["-fa", "off"])
    if opts.get("jinja", True):
        cmd.append("--jinja")
    rf = str(opts.get("reasoning_format") or "").strip()
    if rf and rf != "none":
        cmd.extend(["--reasoning-format", rf])
    ctk = str(opts.get("cache_type_k") or "").strip()
    if ctk and ctk != "f16":
        cmd.extend(["-ctk", ctk])
    ctv = str(opts.get("cache_type_v") or "").strip()
    if ctv and ctv != "f16":
        cmd.extend(["-ctv", ctv])
    sm = str(opts.get("split_mode") or "").strip()
    if sm and sm != "layer":
        cmd.extend(["-sm", sm])
    rs = str(opts.get("rope_scaling") or "").strip()
    if rs:
        cmd.extend(["--rope-scaling", rs])
    rfb = float(opts.get("rope_freq_base") or 0)
    if rfb > 0:
        cmd.extend(["--rope-freq-base", str(rfb)])
    rfs = float(opts.get("rope_freq_scale") or 0)
    if rfs > 0:
        cmd.extend(["--rope-freq-scale", str(rfs)])
    if not opts.get("kv_offload", True):
        cmd.append("--no-kv-offload")
    if not opts.get("mmap", True):
        cmd.append("--no-mmap")
    if opts.get("mlock", False):
        cmd.append("--mlock")
    if not opts.get("cont_batching", True):
        cmd.append("--no-cont-batching")
    if opts.get("metrics", False):
        cmd.append("--metrics")
    if opts.get("temp") is not None:
        cmd.extend(["--temp", str(float(opts["temp"]))])
    if opts.get("top_p") is not None:
        cmd.extend(["--top-p", str(float(opts["top_p"]))])
    if opts.get("top_k") is not None:
        cmd.extend(["--top-k", str(int(opts["top_k"]))])
    if opts.get("min_p") is not None:
        cmd.extend(["--min-p", str(float(opts["min_p"]))])
    if opts.get("repeat_penalty") is not None:
        cmd.extend(["--repeat-penalty", str(float(opts["repeat_penalty"]))])
    if full_mmproj:
        cmd.extend(["--mmproj", full_mmproj])
    api_key = (cfg.get("api_key") or os.environ.get("LLAMACPP_API_KEY") or "").strip()
    if bind_host == "0.0.0.0" and api_key:
        cmd.extend(["--api-key", api_key])
    extra = str(opts.get("extra_args") or "").strip()
    if extra:
        cmd.extend(shlex.split(extra))

    _server_logs.clear()
    _server_logs.append(f"$ {' '.join(shlex.quote(c) for c in cmd)}")

    lib_dirs = [os.path.dirname(bin_path), get_bin_dir()]
    _ensure_libgomp(lib_dirs)

    env = os.environ.copy()
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join([d for d in lib_dirs if d] + ([existing_ld] if existing_ld else []))

    detail_label = f"Loading {alias}" + (f" + {os.path.basename(full_mmproj)}" if full_mmproj else "")
    with _load_lock:
        _load_state.update({
            "active": True,
            "state": "running",
            "model_name": alias,
            "current": 5,
            "total": 100,
            "detail": detail_label,
            "message": "Starting llama-server…",
            "started_at": time.time(),
        })

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
    except OSError as exc:
        with _load_lock:
            _load_state["active"] = False
            _load_state["state"] = "error"
            _load_state["message"] = f"Failed to launch llama-server: {exc}"
        return jsonify({"ok": False, "error": f"Failed to launch llama-server: {exc}"}), 500

    threading.Thread(target=_stream_process_logs, args=(proc,), daemon=True).start()

    with _server_lock:
        _server_proc = proc
        _server_port = port
        _server_model = {
            "name": alias,
            "filename": os.path.basename(full_model),
            "rel_path": rel_path.replace("\\", "/"),
            "mmproj_filename": os.path.basename(full_mmproj) if full_mmproj else "",
            "mmproj_rel_path": mmproj_path.replace("\\", "/") if full_mmproj else "",
        }
        _server_options = opts
        _server_started_at = time.time()

    # Wait up to 60s for llama-server /health to report ready.
    deadline = time.monotonic() + 60.0
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(list(_server_logs)[-12:])
            _stop_server_process()
            with _load_lock:
                _load_state["active"] = False
                _load_state["state"] = "error"
                _load_state["message"] = f"llama-server exited with code {proc.returncode}"
            hint = ""
            if "libgomp.so.1" in tail:
                hint = "\n\nHint: libgomp1 is missing from the system/container. Update/rebuild the SDCodex Docker image or run `apt-get install -y libgomp1`."
            return jsonify({
                "ok": False,
                "error": f"llama-server exited with code {proc.returncode}:\n{tail}{hint}",
            }), 500
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if r.status_code == 200:
                ready = True
                break
        except Exception:
            pass
        time.sleep(0.4)

    with _load_lock:
        _load_state["active"] = False
        _load_state["state"] = "completed"
        _load_state["current"] = 100
        _load_state["message"] = f"Loaded {alias}" if ready else f"Started {alias} (still warming up)"

    return jsonify({
        "ok": True,
        "ready": ready,
        "server": _server_health_snapshot(),
    })


@llamaccp_api.post("/server/stop")
def api_server_stop():
    _stop_server_process()
    return jsonify({"ok": True, "server": _server_health_snapshot()})


@llamaccp_api.get("/server/logs")
def api_server_logs():
    return jsonify({"ok": True, "lines": list(_server_logs)})


# --------------------------------------------------------------------------- #
#  OpenAI-Compatible Endpoints (/llamaccp/v1/*)
# --------------------------------------------------------------------------- #

def _active_upstream_port() -> int | None:
    with _server_lock:
        if _server_proc is not None and _server_proc.poll() is None and _server_port is not None:
            return _server_port
    return None


def _upstream_auth_headers() -> dict[str, str]:
    cfg = load_settings()
    key = (cfg.get("api_key") or os.environ.get("LLAMACPP_API_KEY") or "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def _proxy_openai_post(subpath: str):
    port = _active_upstream_port()
    if port is None:
        return jsonify({
            "error": {
                "message": "No model is currently loaded in Llamaccp. Load a GGUF model first.",
                "type": "server_error",
                "code": "model_not_loaded",
            }
        }), 503

    body = request.get_json(silent=True)
    if body is None:
        return jsonify({"error": {"message": "Invalid JSON body", "type": "invalid_request_error"}}), 400

    url = f"http://127.0.0.1:{port}{subpath}"
    is_stream = bool(body.get("stream"))
    try:
        upstream = requests.post(
            url, json=body, headers=_upstream_auth_headers(), stream=is_stream, timeout=(10, 600)
        )
    except requests.RequestException as exc:
        return jsonify({
            "error": {"message": f"llama-server connection failed: {exc}", "type": "server_error"}
        }), 502

    if not is_stream:
        return Response(
            upstream.content,
            status=upstream.status_code,
            content_type=upstream.headers.get("Content-Type", "application/json"),
        )

    def _generate():
        try:
            for chunk in upstream.iter_content(chunk_size=None):
                if chunk:
                    yield chunk
        finally:
            upstream.close()

    return Response(
        stream_with_context(_generate()),
        status=upstream.status_code,
        content_type=upstream.headers.get("Content-Type", "text/event-stream"),
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@llamaccp_openai.get("/models")
def openai_models():
    port = _active_upstream_port()
    if port is None:
        return jsonify({"object": "list", "data": []})
    try:
        r = requests.get(f"http://127.0.0.1:{port}/v1/models", headers=_upstream_auth_headers(), timeout=5)
        return Response(r.content, status=r.status_code, content_type=r.headers.get("Content-Type", "application/json"))
    except requests.RequestException as exc:
        return jsonify({"error": {"message": str(exc), "type": "server_error"}}), 502


@llamaccp_openai.post("/chat/completions")
def openai_chat_completions():
    return _proxy_openai_post("/v1/chat/completions")


@llamaccp_openai.post("/completions")
def openai_completions():
    return _proxy_openai_post("/v1/completions")


@llamaccp_openai.post("/embeddings")
def openai_embeddings():
    return _proxy_openai_post("/v1/embeddings")
