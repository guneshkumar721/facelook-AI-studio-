"""
FaceLook VISION AI — Google Colab GPU Worker Launcher & Pretrained Model Auto-Configurator.
Ownership: Original FaceLook Architecture (Apache-2.0).

Auto-detects Colab GPU VRAM & System RAM, configures a compatible open-weights
photorealistic video diffusion model (Wan2.1-T2V-1.3B for free 15GB T4, or
Wan2.1-T2V-14B / CogVideoX-5b for L4/A100 22GB+), enforces the 2s+ human-actor
visual proof gate before serving full-film jobs, and launches the HTTP worker
behind a stable Ngrok HTTPS tunnel using the official Ngrok Python SDK.
"""

import asyncio
from dataclasses import dataclass
import hashlib
import inspect
import json
import os
import secrets
import shutil
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MODEL_PROFILES: Dict[str, Dict[str, str]] = {
    "wan2.1-1.3b": {
        "t2v_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "i2v_model": "",
        "tier": "Free Colab T4 (15 GB VRAM / 12.7 GB RAM)",
        "native_res": "832x480 @ 16 FPS",
    },
    "cogvideox-2b": {
        "t2v_model": "THUDM/CogVideoX-2b",
        "i2v_model": "",
        "tier": "Free Colab T4 (15 GB VRAM / 12.7 GB RAM)",
        "native_res": "720x480 @ 8 FPS",
    },
    "wan2.1-14b": {
        "t2v_model": "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "i2v_model": "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
        "tier": "Colab Pro L4 / A100 (>=22 GB VRAM & >=32 GB RAM)",
        "native_res": "1280x720 @ 16 FPS",
    },
    "cogvideox-5b": {
        "t2v_model": "THUDM/CogVideoX-5b",
        "i2v_model": "THUDM/CogVideoX-5b-I2V",
        "tier": "Colab Pro L4 / A100 (>=22 GB VRAM & >=28 GB RAM)",
        "native_res": "720x480 / 1280x720",
    },
    "ltx-video": {
        "t2v_model": "Lightricks/LTX-Video-0.9.5",
        "i2v_model": "Lightricks/LTX-Video-0.9.5",
        "tier": "Colab T4 / L4 / A100",
        "native_res": "768x512 @ 24 FPS",
    },
}


@dataclass(frozen=True)
class ColabHardwareProfile:
    gpu_available: bool
    gpu_name: str
    vram_mb: int
    system_ram_gb: float
    free_disk_gb: float


def token_fingerprint(token: str) -> str:
    if not token:
        return "none"
    return f"sha256:{hashlib.sha256(token.encode('utf-8')).hexdigest()[:12]}"


def resolve_colab_secret(name: str) -> str:
    """
    Reads a secret securely from Google Colab Secrets (`userdata.get`) with
    fallback to environment variables for headless/local runs. Never logs or prints secrets.
    """
    try:
        from google.colab import userdata  # type: ignore

        val = userdata.get(name)
        if isinstance(val, str) and val.strip():
            return val.strip()
    except Exception:
        pass
    return os.environ.get(name, "").strip()


def resolve_ngrok_authtoken() -> str:
    token = resolve_colab_secret("NGROK_AUTHTOKEN")
    if not token:
        raise RuntimeError(
            "NGROK_AUTHTOKEN not found in Google Colab Secrets. "
            "Open the key icon (Secrets) in Colab, add 'NGROK_AUTHTOKEN', enable 'Notebook access', and re-run Step 6."
        )
    return token


def _normalize_domain(raw_domain: str) -> str:
    cleaned = raw_domain.strip()
    if cleaned.startswith("https://"):
        cleaned = cleaned[len("https://") :]
    elif cleaned.startswith("http://"):
        cleaned = cleaned[len("http://") :]
    return cleaned.split("/", 1)[0].strip()


def resolve_ngrok_static_domain(api_key: Optional[str] = None) -> str:
    """
    Discovers the account's assigned static Ngrok domain if configured via
    NGROK_DOMAIN secret/env or via NGROK_API_KEY + official Ngrok REST API.
    Never invents or assumes a domain name.
    """
    explicit = resolve_colab_secret("NGROK_DOMAIN")
    if explicit:
        return _normalize_domain(explicit)

    resolved_api_key = (api_key or "").strip() or resolve_colab_secret("NGROK_API_KEY")
    if not resolved_api_key:
        return ""

    req = Request(
        "https://api.ngrok.com/reserved_domains",
        method="GET",
        headers={
            "Authorization": f"Bearer {resolved_api_key}",
            "Ngrok-Version": "2",
            "Accept": "application/json",
        },
    )
    try:
        with urlopen(req, timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for entry in payload.get("reserved_domains", []) or []:
            dom = str(entry.get("domain", "")).strip()
            if dom:
                return _normalize_domain(dom)
    except (HTTPError, URLError, ValueError, TimeoutError):
        return ""
    return ""


def _write_private_token_file(secret_path: str, token: str) -> None:
    tmp_path = f"{secret_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(token)
    try:
        os.chmod(tmp_path, 0o600)
    except OSError:
        pass
    os.replace(tmp_path, secret_path)
    try:
        os.chmod(secret_path, 0o600)
    except OSError:
        pass


def load_or_rotate_worker_token(
    storage_dir: str,
    explicit_token: str = "",
    force_rotate: bool = False,
) -> Tuple[str, str]:
    abs_storage = os.path.abspath(storage_dir)
    normalized_lower = abs_storage.replace("\\", "/").lower()
    if "/content/drive" in normalized_lower or normalized_lower.startswith("/drive"):
        raise ValueError(
            "Refusing to persist worker bearer tokens inside Google Drive. "
            "Keep worker storage in ephemeral local storage (/content/fl_worker_storage) or Colab Secrets."
        )
    os.makedirs(abs_storage, exist_ok=True)
    secret_path = os.path.join(abs_storage, ".fl_worker_token")

    if force_rotate:
        rotated = explicit_token.strip() or f"flk_{secrets.token_urlsafe(24)}"
        _write_private_token_file(secret_path, rotated)
        return rotated, token_fingerprint(rotated)

    cand = explicit_token.strip() or resolve_colab_secret("FL_WORKER_TOKEN")
    if not cand and os.path.isfile(secret_path):
        try:
            with open(secret_path, "r", encoding="utf-8") as fh:
                cand = fh.read().strip()
        except OSError:
            cand = ""
    if not cand or len(cand) < 16:
        cand = f"flk_{secrets.token_urlsafe(24)}"
    _write_private_token_file(secret_path, cand)
    return cand, token_fingerprint(cand)


def detect_colab_hardware(storage_dir: str = ".") -> ColabHardwareProfile:
    abs_storage = os.path.abspath(storage_dir or ".")
    os.makedirs(abs_storage, exist_ok=True)
    usage = shutil.disk_usage(abs_storage)
    free_disk_gb = round(usage.free / (1024.0 ** 3), 2)

    system_ram_gb = 0.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    system_ram_gb = round(kb / (1024.0 * 1024.0), 2)
                    break
    except OSError:
        system_ram_gb = 0.0

    gpu_available = False
    gpu_name = "CPU-only (No CUDA GPU)"
    vram_mb = 0
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            gpu_available = True
            gpu_name = props.name
            vram_mb = int(props.total_memory // (1024 * 1024))
    except ImportError:
        pass

    return ColabHardwareProfile(
        gpu_available=gpu_available,
        gpu_name=gpu_name,
        vram_mb=vram_mb,
        system_ram_gb=system_ram_gb,
        free_disk_gb=free_disk_gb,
    )


def select_colab_model_profile(
    profile_name: str,
    hw: ColabHardwareProfile,
) -> Tuple[str, Dict[str, str]]:
    """
    Chooses a compatible open-weights photorealistic video diffusion model.
    On Free Colab T4 (15 GB VRAM / ~12.7 GB CPU RAM), forces Wan2.1-1.3B (not 14B) to avoid OOM.
    """
    norm = profile_name.strip().lower()
    if norm and norm != "auto" and norm in MODEL_PROFILES:
        return norm, MODEL_PROFILES[norm]

    if hw.gpu_available and hw.vram_mb >= 22000 and hw.system_ram_gb >= 28.0:
        return "wan2.1-14b", MODEL_PROFILES["wan2.1-14b"]
    return "wan2.1-1.3b", MODEL_PROFILES["wan2.1-1.3b"]


def configure_colab_env(
    storage_dir: str,
    checkpoint_dir: str,
    profile_name: str = "auto",
    worker_token: str = "",
    hw: Optional[ColabHardwareProfile] = None,
    rotate_token: bool = False,
) -> Dict[str, str]:
    abs_storage = os.path.abspath(storage_dir)
    abs_ckpt = os.path.abspath(checkpoint_dir)
    os.makedirs(abs_storage, exist_ok=True)
    os.makedirs(abs_ckpt, exist_ok=True)

    hw_info = hw or detect_colab_hardware(abs_storage)
    selected_key, spec = select_colab_model_profile(profile_name, hw_info)
    token, fp = load_or_rotate_worker_token(
        abs_storage,
        explicit_token=worker_token,
        force_rotate=rotate_token,
    )
    static_domain = resolve_ngrok_static_domain()
    ngrok_ready = "yes" if resolve_colab_secret("NGROK_AUTHTOKEN") else "no"

    os.environ["FL_STORAGE_DIR"] = abs_storage
    os.environ["FL_CHECKPOINT_DIR"] = abs_ckpt
    os.environ["FL_WORKER_TOKEN"] = token
    os.environ["FL_PHOTOREAL_T2V_MODEL"] = spec["t2v_model"]
    if spec["i2v_model"]:
        os.environ["FL_PHOTOREAL_I2V_MODEL"] = spec["i2v_model"]
        os.environ["FL_DIFFUSERS_I2V_MODEL"] = spec["i2v_model"]
    else:
        os.environ.pop("FL_PHOTOREAL_I2V_MODEL", None)

    return {
        "profile_key": selected_key,
        "t2v_model": spec["t2v_model"],
        "i2v_model": spec["i2v_model"],
        "tier": spec["tier"],
        "native_res": spec["native_res"],
        "token": token,
        "token_fingerprint": fp,
        "ngrok_authtoken_configured": ngrok_ready,
        "ngrok_static_domain": static_domain,
        "gpu_name": hw_info.gpu_name,
        "vram_mb": str(hw_info.vram_mb),
        "system_ram_gb": str(hw_info.system_ram_gb),
        "free_disk_gb": str(hw_info.free_disk_gb),
        "storage_dir": abs_storage,
        "checkpoint_dir": abs_ckpt,
    }


def run_colab_proof_gate(
    prompt: str = "Photorealistic Bollywood live-action scene: young Indian actor and actress standing in warm golden dusk light on a Mumbai rooftop, natural blinking, head turn, expressive smiling dialogue, realistic skin pores, 35mm cinema lens.",
    out_mp4_path: str = "/content/fl_worker_storage/colab_actor_proof.mp4",
    duration_sec: int = 2,
    width: int = 832,
    height: int = 480,
    fps: int = 24,
    storage_dir: str = "/content/fl_worker_storage",
) -> Dict[str, object]:
    from fl_vision.engines.diffusers_cinema import run_short_actor_visual_proof

    abs_storage = os.path.abspath(storage_dir)
    os.makedirs(abs_storage, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    clamped = max(2, min(10, int(duration_sec)))
    return run_short_actor_visual_proof(
        prompt=prompt,
        out_mp4_path=out_mp4_path,
        width=width,
        height=height,
        fps=fps,
        duration_sec=clamped,
        storage_dir=abs_storage,
    )


def start_background_worker(
    host: str = "127.0.0.1",
    port: int = 8787,
    storage_dir: Optional[str] = None,
    checkpoint_dir: Optional[str] = None,
    token: Optional[str] = None,
):
    from fl_vision.worker.server import WorkerRuntimeState, create_stdlib_server

    s_dir = storage_dir or os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    c_dir = checkpoint_dir or os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    tok = (token or os.environ.get("FL_WORKER_TOKEN", "")).strip()
    if not tok:
        raise ValueError("FL_WORKER_TOKEN must be set before starting worker.")

    state = WorkerRuntimeState(s_dir, c_dir, tok)
    server = create_stdlib_server(host, port, state)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, thread


def _run_ngrok_sync(fn: Callable[..., Any], *args: Any, timeout_sec: float = 30.0, **kwargs: Any) -> Any:
    """
    Invokes official ngrok-python functions safely both from normal Python threads
    and inside Google Colab / Jupyter IPython kernels that already have an active asyncio loop.
    """
    box: Dict[str, Any] = {}

    def _invoke() -> None:
        try:
            res = fn(*args, **kwargs)
            if inspect.isawaitable(res):
                res = asyncio.run(res)
            box["value"] = res
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    try:
        asyncio.get_running_loop()
        loop_running = True
    except RuntimeError:
        loop_running = False

    if loop_running:
        t = threading.Thread(target=_invoke, daemon=True)
        t.start()
        t.join(timeout=timeout_sec)
        if "error" in box:
            raise box["error"]
        if "value" not in box:
            raise TimeoutError("Timed out waiting for official ngrok SDK call.")
        return box["value"]

    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return asyncio.run(res)
    return res


def close_ngrok_tunnel(listener: Any = None, public_url: str = "") -> None:
    try:
        if listener is not None and hasattr(listener, "close") and callable(listener.close):
            _run_ngrok_sync(listener.close, timeout_sec=10.0)
    except Exception:
        pass
    try:
        import ngrok  # type: ignore

        if public_url and hasattr(ngrok, "disconnect"):
            _run_ngrok_sync(ngrok.disconnect, public_url, timeout_sec=10.0)
        elif hasattr(ngrok, "disconnect"):
            _run_ngrok_sync(ngrok.disconnect, timeout_sec=10.0)
    except Exception:
        pass


def launch_ngrok_tunnel(
    port: int = 8787,
    authtoken: Optional[str] = None,
    domain: Optional[str] = None,
    timeout_sec: int = 30,
) -> Tuple[Any, str, Dict[str, Any]]:
    """
    Starts a public HTTPS Ngrok tunnel pointing to the local FL-Vision worker on `127.0.0.1:{port}`
    using the official `ngrok` Python SDK. Reuses an assigned static domain when configured.
    """
    try:
        import ngrok  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Official 'ngrok' Python SDK is not installed. Run Step 3 (`pip install ngrok>=1.4.0`)."
        ) from exc

    resolved_token = (authtoken or "").strip() or resolve_ngrok_authtoken()
    resolved_domain = _normalize_domain(domain) if domain is not None else resolve_ngrok_static_domain()

    # Clear stale active listeners from prior Colab cell executions before re-binding.
    close_ngrok_tunnel()

    forward_kwargs: Dict[str, Any] = {
        "addr": f"127.0.0.1:{int(port)}",
        "authtoken": resolved_token,
    }
    if resolved_domain:
        forward_kwargs["domain"] = resolved_domain

    listener = _run_ngrok_sync(
        ngrok.forward,
        timeout_sec=float(timeout_sec),
        **forward_kwargs,
    )
    raw_url = listener.url() if hasattr(listener, "url") and callable(listener.url) else getattr(listener, "url", "")
    public_url = str(raw_url or "").strip().rstrip("/")
    if not public_url.startswith("https://"):
        close_ngrok_tunnel(listener, public_url)
        raise RuntimeError(f"Ngrok did not return a valid HTTPS endpoint URL (got {public_url!r}).")

    return listener, public_url, {
        "static_domain": resolved_domain,
        "is_static_domain": bool(resolved_domain),
        "port": int(port),
    }


def verify_worker_public_health(
    public_url: str,
    token: str,
    timeout_sec: int = 20,
    attempts: int = 4,
    retry_delay_sec: float = 1.5,
) -> Dict[str, Any]:
    health_url = f"{public_url.rstrip('/')}/api/v1/health"
    last_err: Optional[Exception] = None
    for idx in range(max(1, attempts)):
        req = Request(
            health_url,
            method="GET",
            headers={
                "Authorization": f"Bearer {token}",
                "ngrok-skip-browser-warning": "1",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Unexpected health HTTP status: {resp.status}")
                payload = json.loads(resp.read().decode("utf-8"))
                if payload.get("status") != "ok":
                    raise RuntimeError(f"Unexpected health status payload: {payload.get('status')}")
                return payload
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if idx + 1 < max(1, attempts):
                time.sleep(retry_delay_sec)
    raise RuntimeError(
        f"Public Ngrok health check failed at {health_url}: {type(last_err).__name__}: {last_err}"
    )


def diagnose_worker_routes(
    public_url: str,
    token: str,
    timeout_sec: int = 15,
) -> Dict[str, Any]:
    """
    Runs safe diagnostics over both `/api/v1/health` and `/api/v1/health/`
    and extracts GPU/weights/T2V/I2V status without ever logging secrets or tokens.
    """
    base = public_url.rstrip("/")
    route_results: Dict[str, int] = {}
    last_payload: Dict[str, Any] = {}
    for suffix in ("/api/v1/health", "/api/v1/health/"):
        req = Request(
            f"{base}{suffix}",
            method="GET",
            headers={
                "Authorization": f"Bearer {token}",
                "ngrok-skip-browser-warning": "1",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=timeout_sec) as resp:
                route_results[suffix] = int(resp.status)
                last_payload = json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            route_results[suffix] = int(err.code)
        except Exception:
            route_results[suffix] = 0

    return {
        "worker_connected": route_results.get("/api/v1/health") == 200 and route_results.get("/api/v1/health/") == 200,
        "routes": route_results,
        "cuda_available": bool(last_payload.get("cuda_available", last_payload.get("capabilities", {}).get("gpu_available", False))),
        "gpu_device": str(last_payload.get("gpu_device", last_payload.get("capabilities", {}).get("device_name", "Unknown"))),
        "vram_mb": int(last_payload.get("vram_mb", last_payload.get("capabilities", {}).get("vram_mb", 0))),
        "weights_downloaded": bool(last_payload.get("weights_downloaded", False)),
        "model_loaded": bool(last_payload.get("model_loaded", False)),
        "inference_ready": bool(last_payload.get("inference_ready", last_payload.get("photorealistic_ready", False))),
        "t2v_ready": bool(last_payload.get("t2v_ready", False)),
        "i2v_ready": bool(last_payload.get("i2v_ready", False)),
        "token_fingerprint": str(last_payload.get("token_fingerprint", token_fingerprint(token))),
    }


def run_managed_worker_tunnel(
    server: Any,
    state: Any,
    listener: Any,
    public_url: str,
    port: int = 8787,
    authtoken: Optional[str] = None,
    domain: Optional[str] = None,
    poll_interval_sec: float = 20.0,
    stop_event: Optional[threading.Event] = None,
    max_cycles: Optional[int] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """
    Keeps the Ngrok listener alive and automatically reconnects if the tunnel drops,
    reusing the assigned static domain when available.
    """
    active_listener = listener
    active_url = public_url
    reconnect_count = 0
    cycles = 0

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_cycles is not None and cycles >= max_cycles:
                break
            sleep_fn(poll_interval_sec)
            cycles += 1
            if stop_event is not None and stop_event.is_set():
                break

            try:
                verify_worker_public_health(active_url, state.expected_token, timeout_sec=10, attempts=1)
            except Exception:
                close_ngrok_tunnel(active_listener, active_url)
                active_listener, active_url, _ = launch_ngrok_tunnel(
                    port=port,
                    authtoken=authtoken,
                    domain=domain,
                )
                verify_worker_public_health(active_url, state.expected_token, timeout_sec=15, attempts=3)
                reconnect_count += 1
                pair_info = state.issue_pairing_code(public_url=active_url, ttl_sec=300)
                print(f"[Tunnel Reconnected #{reconnect_count}] Worker Base URL: {active_url}")
                print(f"[Tunnel Reconnected #{reconnect_count}] New 5-Min Pairing Code: {pair_info['code']}")
    except KeyboardInterrupt:
        pass
    finally:
        close_ngrok_tunnel(active_listener, active_url)
        try:
            server.shutdown()
            server.server_close()
        except Exception:
            pass
    return {"public_url": active_url, "reconnects": reconnect_count, "cycles": cycles}


if __name__ == "__main__":
    s_dir = os.environ.get("FL_STORAGE_DIR", "./fl_worker_storage")
    c_dir = os.environ.get("FL_CHECKPOINT_DIR", "./checkpoints")
    port = int(os.environ.get("FL_WORKER_PORT", "8787"))
    cfg = configure_colab_env(s_dir, c_dir)
    print(
        "Configured FL-Vision GPU Worker:",
        {k: ("[REDACTED]" if k == "token" else v) for k, v in cfg.items()},
    )
    srv, st, _ = start_background_worker("127.0.0.1", port, s_dir, c_dir, cfg["token"])
    print(f"Worker listening on port {port} (fingerprint={cfg['token_fingerprint']})")
    try:
        if cfg["ngrok_authtoken_configured"] == "yes":
            tun, url, meta = launch_ngrok_tunnel(port=port, domain=cfg["ngrok_static_domain"] or None)
            verify_worker_public_health(url, cfg["token"])
            pair = st.issue_pairing_code(public_url=url, ttl_sec=300)
            print("Worker Base URL :", url)
            print("Static Domain   :", "Yes" if meta["is_static_domain"] else "Session URL")
            print("Pairing Code    :", pair["code"])
            run_managed_worker_tunnel(
                srv,
                st,
                tun,
                url,
                port=port,
                domain=cfg["ngrok_static_domain"] or None,
            )
        else:
            while True:
                time.sleep(60)
    except KeyboardInterrupt:
        srv.shutdown()
        srv.server_close()
        sys.exit(0)
