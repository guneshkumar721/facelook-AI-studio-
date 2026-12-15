"""
Builds a 100% self-contained FaceLook_Colab_GPU_Worker.ipynb containing an embedded
compressed snapshot of `fl_vision_engine/fl_vision`, `fl_vision_engine/colab/colab_launch.py`,
and `pyproject.toml`, then exports identical copies to:
  - fl_vision_engine/colab/FaceLook_Colab_GPU_Worker.ipynb
  - delivery/FaceLook_Colab_GPU_Worker.ipynb
  - app/src/main/assets/FaceLook_Colab_GPU_Worker.ipynb
"""

import base64
import io
import json
import os
import tarfile


def build_embedded_engine_b64(engine_root: str) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        pyproj = os.path.join(engine_root, "pyproject.toml")
        if os.path.isfile(pyproj):
            tar.add(pyproj, arcname="pyproject.toml")

        for sub in ("fl_vision", "colab"):
            base_sub = os.path.join(engine_root, sub)
            for root, dirs, files in os.walk(base_sub):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
                for fname in sorted(files):
                    if fname.endswith((".pyc", ".pyo", ".ipynb")) or fname == "build_standalone_notebook.py":
                        continue
                    full_path = os.path.join(root, fname)
                    rel_path = os.path.relpath(full_path, engine_root)
                    tar.add(full_path, arcname=rel_path)

        # Ensure colab/__init__.py exists so `from colab.colab_launch import ...` works cleanly
        colab_init = os.path.join(engine_root, "colab", "__init__.py")
        if not os.path.exists(colab_init):
            info = tarfile.TarInfo(name="colab/__init__.py")
            payload = b"# FaceLook Colab Launcher Package\n"
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))

    return base64.b64encode(buf.getvalue()).decode("ascii")


def _nb_lines(lines: list[str]) -> list[str]:
    """Ensure every line except the last ends with \\n as required by nbformat v4."""
    if not lines:
        return []
    return [line if (i == len(lines) - 1 or line.endswith("\n")) else f"{line}\n" for i, line in enumerate(lines)]


def create_notebook_dict(engine_b64: str) -> dict:
    b64_lines = [engine_b64[i : i + 100] for i in range(0, len(engine_b64), 100)]

    cell2_source = _nb_lines(
        [
            "#@title Step 2: Extract Built-In FaceLook Engine (Preserves Checkpoints & Videos)",
            "import base64, io, os, shutil, sys, tarfile",
            "",
            'BASE_DIR = "/content" if os.path.isdir("/content") else os.getcwd()',
            'ENGINE_ROOT = os.path.join(BASE_DIR, "fl_vision_engine")',
            'STORAGE_DIR = os.path.join(BASE_DIR, "fl_worker_storage")',
            'CHECKPOINT_DIR = os.path.join(ENGINE_ROOT, "checkpoints")',
            "",
            "os.makedirs(ENGINE_ROOT, exist_ok=True)",
            "os.makedirs(STORAGE_DIR, exist_ok=True)",
            "os.makedirs(CHECKPOINT_DIR, exist_ok=True)",
            "",
            "# Refresh only engine source code — preserve downloaded checkpoints, HF cache, and generated videos",
            'for _sub in ("fl_vision", "colab"):',
            "    shutil.rmtree(os.path.join(ENGINE_ROOT, _sub), ignore_errors=True)",
            '_pyproj = os.path.join(ENGINE_ROOT, "pyproject.toml")',
            "if os.path.exists(_pyproj):",
            "    os.remove(_pyproj)",
            "",
            'ENGINE_TAR_GZ_B64 = """',
            *b64_lines,
            '""".replace("\\n", "").strip()',
            "raw_bytes = base64.b64decode(ENGINE_TAR_GZ_B64)",
            'extract_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}',
            'with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as tar:',
            "    tar.extractall(ENGINE_ROOT, **extract_kwargs)",
            "",
            "if ENGINE_ROOT not in sys.path:",
            "    sys.path.insert(0, ENGINE_ROOT)",
            "os.chdir(ENGINE_ROOT)",
            'print("FaceLook Engine extracted cleanly to:", ENGINE_ROOT)',
            'print("Worker Storage preserved at:", STORAGE_DIR)',
            'print("Checkpoints preserved at:", CHECKPOINT_DIR)',
        ]
    )

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "FaceLook_Colab_GPU_Worker.ipynb",
                "provenance": [],
                "gpuType": "T4",
                "machine_shape": "hm",
            },
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": _nb_lines([
                    "# FaceLook VISION AI — One-Click Live-Action Bollywood GPU Worker (Ngrok)",
                    "",
                    "**Everything runs inside this single file.** Connects cleanly via **Ngrok HTTPS** with secret-safe pairing.",
                    "",
                    "### Setup Steps:",
                    "1. Top menu: **Runtime → Change runtime type → T4 GPU → Save**",
                    "2. Left sidebar **🔑 Secrets**: add **`NGROK_AUTHTOKEN`** and enable **Notebook access**. *(Optional: add **`NGROK_DOMAIN`** for your reserved static Ngrok domain and **`FL_WORKER_TOKEN`** for manual header auth.)*",
                    "3. Tap **Runtime → Run all**.",
                    "4. Watch the **2-second live-action human actor proof MP4** in **Step 5** first (no synthetic fallback).",
                    "5. In **Step 6**, tap **1-Tap Auto-Pair FaceLook App** (or paste the Ngrok base URL + 5-min Pairing Code into **Engine → Compute & Settings**). Secrets are never printed or saved to Google Drive.",
                    "6. *Colab / Quota Note:* Free GPU runtimes disconnect after inactivity — if the Ngrok tunnel expires, re-run Step 6. If Colab shows *'Cannot connect to GPU backend'* quota limit, upload this same `.ipynb` to **Kaggle Notebooks (Free T4 x2 GPU, 30 hrs/week)** and add `NGROK_AUTHTOKEN` in Kaggle Secrets.",
                ]),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": _nb_lines([
                    "#@title Step 1: Check NVIDIA GPU (Must Not Be CPU)",
                    "import os, shutil, subprocess, torch",
                    "",
                    'gpu_check = subprocess.run(["nvidia-smi"], capture_output=True, text=True)',
                    "if gpu_check.returncode != 0 or not torch.cuda.is_available():",
                    "    raise RuntimeError(",
                    '        "GPU ON NAHI HAI! Upar Colab menu mein Runtime -> Change runtime type -> T4 GPU select karke Save dabayein, fir dubara Run all karein."',
                    "    )",
                    "props = torch.cuda.get_device_properties(0)",
                    "vram_gb = round(props.total_memory / (1024 ** 3), 2)",
                    'disk_root = "/content" if os.path.isdir("/content") else "."',
                    "free_disk_gb = round(shutil.disk_usage(disk_root).free / (1024 ** 3), 2)",
                    'print(f"GPU Ready: {props.name} | VRAM: {vram_gb} GB | Free Disk: {free_disk_gb} GB")',
                ]),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": cell2_source,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": _nb_lines([
                    "#@title Step 3: Install Photorealistic AI Packages & Official Ngrok SDK (Automatic)",
                    "import importlib.util, shutil, subprocess, sys",
                    "",
                    "pkgs = [",
                    '    "diffusers>=0.33.0", "transformers>=4.49.0", "accelerate>=1.2.0", "bitsandbytes>=0.45.0",',
                    '    "huggingface_hub>=0.28.0", "sentencepiece>=0.2.0", "protobuf>=4.25.0", "ftfy>=6.2.0",',
                    '    "safetensors>=0.4.2", "pillow>=10.0.0", "imageio-ffmpeg>=0.4.9",',
                    '    "fastapi>=0.110.0", "uvicorn[standard]>=0.27.0", "ngrok>=1.4.0"',
                    "]",
                    "# Skip reinstalling heavy packages already present in active runtime to keep setup fast",
                    "missing = [",
                    "    p for p in pkgs",
                    '    if importlib.util.find_spec(p.split(">=")[0].split("[")[0].replace("-", "_")) is None',
                    "]",
                    "if missing:",
                    '    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *pkgs], check=True)',
                    "else:",
                    '    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "ngrok>=1.4.0"], check=True)',
                    "",
                    'if not shutil.which("ffmpeg"):',
                    '    subprocess.run(["apt-get", "-qq", "update"], check=True)',
                    '    subprocess.run(["apt-get", "-qq", "install", "-y", "ffmpeg"], check=True)',
                    "",
                    "import diffusers, ngrok, transformers",
                    'print(f"AI + Tunnel Stack Ready: diffusers={diffusers.__version__}, transformers={transformers.__version__}, ngrok={getattr(ngrok, \'__version__\', \'installed\')}")',
                ]),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": _nb_lines([
                    "#@title Step 4: Auto-Configure Pretrained Model & Secret-Safe Auth",
                    'MODEL_PROFILE = "auto"  #@param ["auto", "wan2.1-1.3b", "cogvideox-2b", "wan2.1-14b", "cogvideox-5b", "ltx-video"]',
                    'WORKER_PORT = 8787  #@param {type:"integer"}',
                    'INFERENCE_STEPS = 18  #@param {type:"slider", min:12, max:50, step:1}',
                    'ROTATE_WORKER_TOKEN = False  #@param {type:"boolean"}',
                    "",
                    "import os, sys",
                    "",
                    'BASE_DIR = "/content" if os.path.isdir("/content") else os.getcwd()',
                    'ENGINE_ROOT = os.path.join(BASE_DIR, "fl_vision_engine")',
                    'STORAGE_DIR = os.path.join(BASE_DIR, "fl_worker_storage")',
                    'CHECKPOINT_DIR = os.path.join(ENGINE_ROOT, "checkpoints")',
                    "os.makedirs(STORAGE_DIR, exist_ok=True)",
                    "os.makedirs(CHECKPOINT_DIR, exist_ok=True)",
                    "",
                    "if ENGINE_ROOT not in sys.path:",
                    "    sys.path.insert(0, ENGINE_ROOT)",
                    'os.environ["FL_PHOTOREAL_STEPS"] = str(INFERENCE_STEPS)',
                    "",
                    "from colab.colab_launch import configure_colab_env",
                    "from fl_vision.engines.diffusers_cinema import probe_photorealistic_cinema_status",
                    "",
                    "cfg = configure_colab_env(",
                    "    storage_dir=STORAGE_DIR,",
                    "    checkpoint_dir=CHECKPOINT_DIR,",
                    "    profile_name=MODEL_PROFILE,",
                    "    rotate_token=bool(ROTATE_WORKER_TOKEN),",
                    ")",
                    "status = probe_photorealistic_cinema_status(STORAGE_DIR)",
                    'print("Selected T2V   :", cfg["t2v_model"])',
                    'print("Selected I2V   :", cfg["i2v_model"] or "None (T2V-only on T4 15GB — Neural I2V disabled)")',
                    'print("Hardware Tier  :", cfg["tier"])',
                    'print("CUDA / GPU     :", f"{status.cuda_available} | {status.gpu_device} ({status.vram_mb} MB VRAM)")',
                    'print("HF Weights     :", "Cached on disk" if status.weights_downloaded else "Will download from HuggingFace on Step 5 first run")',
                    'print("Capability     :", f"T2V={status.t2v_ready} | I2V={status.i2v_ready} | Inference Ready={status.inference_ready}")',
                    'print("System RAM     :", cfg["system_ram_gb"], "GB | Low-RAM 2-Stage:", "ON" if float(cfg["system_ram_gb"]) < 24.0 else "OFF")',
                    'print("Storage Dir    :", cfg["storage_dir"], "| Free Disk:", cfg["free_disk_gb"], "GB")',
                    'print("Worker Auth    : [REDACTED] (fingerprint:", cfg["token_fingerprint"] + ")")',
                    'print("Ngrok Secret   :", "Configured" if cfg["ngrok_authtoken_configured"] == "yes" else "Missing (add NGROK_AUTHTOKEN in Colab Secrets before Step 6)")',
                    'if cfg["ngrok_static_domain"]:',
                    '    print("Static Domain  :", cfg["ngrok_static_domain"])',
                    "if not status.ready:",
                    '    raise RuntimeError(f"Backend not ready: {status.missing_requirements}")',
                ]),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": _nb_lines([
                    "#@title Step 5: TEST FIRST — Generate & Watch 2s Live-Action Human-Actor Proof Video",
                    'PROOF_PROMPT = "Photorealistic 35mm live-action Bollywood cinema close-up: young Indian actor and actress standing in warm golden dusk light on a busy Mumbai street, sharp focus on faces, natural skin pores, blinking eyes, smiling conversation, realistic hair and fabric texture."  #@param {type:"string"}',
                    'PROOF_DURATION_SEC = 2  #@param {type:"slider", min:2, max:10, step:1}',
                    "",
                    "import base64, json, os, sys",
                    "from IPython.display import HTML, display",
                    "",
                    'BASE_DIR = "/content" if os.path.isdir("/content") else os.getcwd()',
                    'ENGINE_ROOT = os.path.join(BASE_DIR, "fl_vision_engine")',
                    'STORAGE_DIR = os.path.join(BASE_DIR, "fl_worker_storage")',
                    'CHECKPOINT_DIR = os.path.join(ENGINE_ROOT, "checkpoints")',
                    "os.makedirs(STORAGE_DIR, exist_ok=True)",
                    "os.makedirs(CHECKPOINT_DIR, exist_ok=True)",
                    "if ENGINE_ROOT not in sys.path:",
                    "    sys.path.insert(0, ENGINE_ROOT)",
                    "",
                    "from colab.colab_launch import configure_colab_env, run_colab_proof_gate",
                    "",
                    'if not os.environ.get("FL_PHOTOREAL_T2V_MODEL"):',
                    '    cfg = configure_colab_env(STORAGE_DIR, CHECKPOINT_DIR, profile_name=globals().get("MODEL_PROFILE", "auto"))',
                    "",
                    'proof_mp4 = os.path.join(STORAGE_DIR, "colab_actor_proof.mp4")',
                    'print(f"Generating {PROOF_DURATION_SEC}s real human-actor proof clip using cached weights if already present...")',
                    "proof_result = run_colab_proof_gate(",
                    "    prompt=PROOF_PROMPT,",
                    "    out_mp4_path=proof_mp4,",
                    "    duration_sec=PROOF_DURATION_SEC,",
                    "    width=832,",
                    "    height=480,",
                    "    fps=24,",
                    "    storage_dir=STORAGE_DIR,",
                    ")",
                    "print(json.dumps(proof_result, indent=2))",
                    'if os.path.exists(proof_mp4):',
                    '    with open(proof_mp4, "rb") as fh:',
                    '        b64_vid = base64.b64encode(fh.read()).decode("ascii")',
                    '    status_title = f"Live-Action Human-Actor Proof {proof_result.get(\'verification_result\', \'PASSED\')} ({proof_result.get(\'final_duration_sec\', proof_result[\'duration_sec\'])}s • {proof_result.get(\'model_name\', \'\')})"',
                    '    title_color = "#44e0a0" if proof_result.get("verified") else "#fbbf24"',
                    "    display(HTML(f'''",
                    "    <div style='padding:12px;background:#0e1726;border-radius:10px;color:#e6f1ff;font-family:sans-serif'>",
                    "      <h3 style='margin:0 0 8px 0;color:{title_color}'>{status_title}</h3>",
                    "      <video width='100%' style='max-width:640px;border-radius:8px' controls autoplay loop>",
                    "        <source src='data:video/mp4;base64,{b64_vid}' type='video/mp4'>",
                    "      </video>",
                    "    </div>",
                    "    '''))",
                    'if not proof_result.get("verified"):',
                    '    raise RuntimeError(f"PROOF FAILED (Cartoon/Static blocked): {proof_result.get(\'message\')}")',
                ]),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": _nb_lines([
                    "#@title Step 6: Connect Colab GPU via Ngrok HTTPS (Auto-Pair & Reconnect)",
                    "import os, sys, urllib.parse",
                    "from IPython.display import HTML, display",
                    "",
                    'BASE_DIR = "/content" if os.path.isdir("/content") else os.getcwd()',
                    'ENGINE_ROOT = os.path.join(BASE_DIR, "fl_vision_engine")',
                    'STORAGE_DIR = os.path.join(BASE_DIR, "fl_worker_storage")',
                    'CHECKPOINT_DIR = os.path.join(ENGINE_ROOT, "checkpoints")',
                    "os.makedirs(STORAGE_DIR, exist_ok=True)",
                    "os.makedirs(CHECKPOINT_DIR, exist_ok=True)",
                    "if ENGINE_ROOT not in sys.path:",
                    "    sys.path.insert(0, ENGINE_ROOT)",
                    "",
                    "from colab.colab_launch import (",
                    "    close_ngrok_tunnel,",
                    "    configure_colab_env,",
                    "    diagnose_worker_routes,",
                    "    launch_ngrok_tunnel,",
                    "    resolve_ngrok_authtoken,",
                    "    resolve_ngrok_static_domain,",
                    "    run_managed_worker_tunnel,",
                    "    start_background_worker,",
                    "    verify_worker_public_health,",
                    ")",
                    "",
                    'if "cfg" not in globals() or not isinstance(globals().get("cfg"), dict):',
                    '    cfg = configure_colab_env(STORAGE_DIR, CHECKPOINT_DIR, profile_name=globals().get("MODEL_PROFILE", "auto"))',
                    'active_port = int(globals().get("WORKER_PORT", 8787))',
                    "",
                    "# Cleanly tear down any previous worker/tunnel on cell rerun",
                    'prev_srv = globals().get("_FL_ACTIVE_SERVER")',
                    "if prev_srv is not None:",
                    "    try:",
                    "        prev_srv.shutdown()",
                    "        prev_srv.server_close()",
                    "    except Exception:",
                    "        pass",
                    'close_ngrok_tunnel(globals().get("_FL_ACTIVE_LISTENER"), globals().get("_FL_ACTIVE_URL", ""))',
                    "",
                    "ngrok_token = resolve_ngrok_authtoken()",
                    "static_domain = resolve_ngrok_static_domain()",
                    "",
                    "server, state, srv_thread = start_background_worker(",
                    '    host="127.0.0.1",',
                    "    port=active_port,",
                    "    storage_dir=STORAGE_DIR,",
                    "    checkpoint_dir=CHECKPOINT_DIR,",
                    '    token=cfg["token"],',
                    ")",
                    "listener, public_url, tunnel_meta = launch_ngrok_tunnel(",
                    "    port=active_port,",
                    "    authtoken=ngrok_token,",
                    "    domain=static_domain or None,",
                    "    timeout_sec=30,",
                    ")",
                    "health_payload = verify_worker_public_health(public_url, cfg[\"token\"], timeout_sec=20)",
                    "diag = diagnose_worker_routes(public_url, cfg[\"token\"], timeout_sec=15)",
                    "pair_info = state.issue_pairing_code(public_url=public_url, ttl_sec=300)",
                    "_FL_ACTIVE_SERVER = server",
                    "_FL_ACTIVE_LISTENER = listener",
                    "_FL_ACTIVE_URL = public_url",
                    "",
                    "deep_link = (",
                    '    f"facelook://pair?url={urllib.parse.quote(public_url, safe=\'\')}&code={urllib.parse.quote(pair_info[\'code\'], safe=\'\')}"',
                    ")",
                    'domain_badge = "Static Reserved Ngrok Domain" if tunnel_meta.get("is_static_domain") else "Session HTTPS URL (set NGROK_DOMAIN secret for stable URL)"',
                    'gpu_label = f"{diag.get(\'gpu_device\', cfg.get(\'gpu_name\', \'GPU\'))} ({diag.get(\'vram_mb\', 0)} MB)"',
                    'fp_label = pair_info["token_fingerprint"]',
                    "",
                    "display(HTML(f'''",
                    "<div style='padding:16px;background:#0b1320;border:2px solid #22d3ee;border-radius:12px;color:#f8fafc;font-family:sans-serif'>",
                    "  <h2 style='margin-top:0;color:#22d3ee'>FaceLook VISION AI GPU Worker ONLINE</h2>",
                    "  <p><b>Verified Public HTTPS URL:</b><br><code style='font-size:15px;color:#4ade80'>{public_url}</code><br><small style='color:#94a3b8'>{domain_badge} &bull; {gpu_label}</small></p>",
                    "  <p><b>Capability Diagnostics:</b><br><small style='color:#cbd5e1'>CUDA={diag['cuda_available']} &bull; Weights Cached={diag['weights_downloaded']} &bull; Model Loaded={diag['model_loaded']} &bull; T2V={diag['t2v_ready']} &bull; I2V={diag['i2v_ready']}</small></p>",
                    "  <p><b>One-Time 5-Min Pairing Code:</b><br><code style='font-size:16px;color:#fbbf24'>{pair_info['code']}</code><br><small style='color:#94a3b8'>Expires in 5 minutes &amp; burns on first use. Auth fingerprint: {fp_label} (raw token redacted).</small></p>",
                    "  <p><a href='{deep_link}' style='display:inline-block;padding:10px 16px;background:#22d3ee;color:#082f49;font-weight:bold;border-radius:8px;text-decoration:none'>1-Tap Auto-Pair in FaceLook App</a></p>",
                    "  <p style='margin-bottom:0;color:#94a3b8'><small>Colab sessions disconnect on inactivity limits. Keep this tab open while generating.</small></p>",
                    "</div>",
                    "'''))",
                    "",
                    'print("Worker Base URL :", public_url)',
                    'print("Domain Mode     :", domain_badge)',
                    'print("Health Routes   :", diag["routes"])',
                    'print("GPU Diagnostics :", gpu_label, "| CUDA=", diag["cuda_available"], "| Weights=", diag["weights_downloaded"], "| T2V=", diag["t2v_ready"], "| I2V=", diag["i2v_ready"])',
                    'print("Pairing Code    :", pair_info["code"], "(5-min single-use — raw token never printed)")',
                    'print("Health Verified : HTTP 200 OK | fingerprint:", fp_label)',
                    "",
                    "run_managed_worker_tunnel(",
                    "    server=server,",
                    "    state=state,",
                    "    listener=listener,",
                    "    public_url=public_url,",
                    "    port=active_port,",
                    "    authtoken=ngrok_token,",
                    "    domain=static_domain or None,",
                    "    poll_interval_sec=20.0,",
                    ")",
                ]),
            },
        ],
    }


def main() -> None:
    colab_dir = os.path.dirname(os.path.abspath(__file__))
    engine_root = os.path.dirname(colab_dir)
    repo_root = os.path.dirname(engine_root)

    engine_b64 = build_embedded_engine_b64(engine_root)
    nb_dict = create_notebook_dict(engine_b64)
    nb_json = json.dumps(nb_dict, indent=1)

    targets = [
        os.path.join(colab_dir, "FaceLook_Colab_GPU_Worker.ipynb"),
        os.path.join(repo_root, "delivery", "FaceLook_Colab_GPU_Worker.ipynb"),
        os.path.join(repo_root, "app", "src", "main", "assets", "FaceLook_Colab_GPU_Worker.ipynb"),
    ]
    for path in targets:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(nb_json)
        print(f"Wrote standalone notebook ({len(nb_json) // 1024} KB): {path}")


if __name__ == "__main__":
    main()
