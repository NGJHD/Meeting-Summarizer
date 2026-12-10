"""GPU detection and LLM model selection.

Which quantisation to run, and where its weights live, is a property of the
machine, not a preference, so both are detected rather than configured.

There is one shipped model: Qwen4-35B-A3B at Unsloth's UD-Q4_K_XL. It is a
mixture-of-experts model -- 35B parameters, about 3B active per token -- so it
is placed differently from the dense Qwen3.8-27B it replaced: the attention,
shared expert and router always sit on the GPU, and only as many layers'
*routed experts* as fit join them; the rest stay in system RAM and the CPU
computes them (`--n-cpu-moe`). That is what lets one file serve every card
from 8 GB up, and why there is no longer a separate Low Quality model: on
an 8 GB card the same weights run with every expert in RAM, at roughly 60% of
the 16 GB speed (BUILD_NOTES 9az).

The Qwen3.8 files are kept as LEGACY_MODELS: selectable while present, never
downloaded, so an install that updated its code but not yet its 36 GB of
weights keeps working on what it has.

The user can still override the choice in the UI. The detection picks the
default; it does not overrule anybody.
"""

from __future__ import annotations

import re
import subprocess
import threading

from . import config

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# The Qwen3.8 dense-model threshold. Only the legacy entries use it now.
#
# 15 GB, not 16: cards advertised as 16 GB report anywhere from 15.8 GB down
# once the driver has taken its share, and a threshold that a 16 GB card fails
# would be worse than useless.
HIGH_MIN_VRAM_MB = 15000

# Headroom for the KV cache at ctx_size 32768 with q8_0 keys and values, plus
# llama.cpp's compute buffers -- for the *dense* legacy models.
#
# Confirmed in GiB on the 16 GB card: IQ3_XXS is 10.18 GiB of weights and sat
# at 11.69 GiB resident with everything on the GPU, so 1.5 GiB it is.
OVERHEAD_GIB = 1.5

# Qwen3.8-27B has 64 transformer blocks, 0-63.
NUM_LAYERS = 64
# Roughly the share of a block's weights that the FFN tensors account for, and
# therefore what moving one block to the CPU actually frees on the GPU.
FFN_FRACTION = 0.67

# --- mixture-of-experts placement (Qwen4) ----------------------------------
#
# Measured on the 16 GB RTX 5060 Ti alone, b13083, ctx 32768, q8_0 KV, MTP
# with its own q8_0 draft cache, -ub 1024, no projector (BUILD_NOTES 9az):
#
#   routed experts in RAM   VRAM peak   prompt tok/s   generation tok/s
#   all 41                   4.7 GB        145             29
#   22                      15.2 GB        277             46.5
#   20                      15.9 GB        234             43   <- at the edge
#   17                      overflow        22              3   <- see below
#
# So the fixed cost -- everything except routed experts, plus KV, compute and
# draft buffers -- is ~4.3 GiB, and each layer's experts moved onto the card
# costs ~550 MiB once its compute share is counted (the files say 0.45-0.55
# GiB of weights per layer).
#
# **Over-placing does not fail on Windows. It gets ten times slower.** The
# driver's sysmem fallback quietly pages device memory into system RAM, so
# nothing errors and nothing is logged: the job simply crawls. That is why the
# reserve is generous -- it also has to carry the desktop (0.5-1.1 GB on the
# card that drives the display) and the cuBLAS workspace taken at the first
# request. Erring by a layer costs ~2% of speed; erring the other way costs 90%.
#
# The fixed part grows with the context window -- KV for the 10 attention
# blocks and the MTP head, and the compute buffers -- by ~870 MiB from 32k to
# 64k (4256 -> ~5130 measured), so it is charged per token of context.
MOE_FIXED_BASE_MIB = 3430
MOE_FIXED_PER_CTX_TOKEN_MIB = 0.0266
MOE_LAYER_MIB = 550
MOE_RESERVE_MIB = 1536


def moe_fixed_mib(ctx_size: int) -> int:
    """Everything on the card except routed experts, at this context."""
    return int(MOE_FIXED_BASE_MIB + MOE_FIXED_PER_CTX_TOKEN_MIB * max(ctx_size, 0))


def _ctx_size() -> int:
    try:
        return int(config.load_config()["llm"].get("ctx_size", 65536))
    except Exception:  # noqa: BLE001 - placement must not fail on a bad config
        return 65536

# Qwen4's chat template raises -- HTTP 500 -- on any reasoning effort outside
# its set. "medium", Qwen3.8's default and what config.json used to send, is
# one of those. Values are translated to the nearest the model accepts.
_QWEN4_EFFORT = {"set": ("xhigh", "high", "low", "off"), "default": "high",
                 "alias": {"medium": "high", "none": "off"}}
_QWEN38_EFFORT = {"set": ("xhigh", "medium", "low", "none"), "default": "medium",
                  "alias": {"high": "medium", "off": "none"}}

_QWEN4_REV = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/"
              "3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/")

MODELS = [
    {
        "key": "q4_k_xl",
        "family": "qwen4",
        # The first shard is what llama.cpp is given; it opens the second from
        # the same folder by itself. Shard 2 is the per-layer n-gram table,
        # 10.7 GiB, which is kept off the GPU (`per_layer_token_embd=CPU`) and
        # read from disk on demand -- it does not need to fit in RAM either.
        "file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "files": [
            {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
             "url": _QWEN4_REV + "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
                    "?download=true",
             "min_size": 24_700_000_000, "size": 24_719_106_144},
            {"file": "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
             "url": _QWEN4_REV + "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
                    "?download=true",
             "min_size": 11_500_000_000, "size": 11_520_258_240},
        ],
        "label": "Qwen4-35B-A3B UD-Q4_K_XL",
        "size_gb": 36.2,
        "min_vram_mb": 0,
        "moe": True,
        # Blocks 0-40; block 40 is the multi-token-prediction head.
        "moe_layers": 41,
        # Earlier builds load the file but silently discard the MTP head, and
        # anything before qwen4exp support does not load it at all.
        "min_build": 13077,
        # The MTP layer is inside the file. On a MoE model it is used even
        # while experts sit in RAM: every measurement in 9az ran with it.
        "spec": "draft-mtp",
        "spec_with_offload": True,
        "effort": _QWEN4_EFFORT,
    },
]

# Models an older install may still have on disk. Never downloaded, never
# offered: they are here so an install that updated its code but not its
# weights keeps running on what it has until the new model arrives.
LEGACY_MODELS = [
    {
        "key": "iq4_xs",
        "family": "qwen3.8",
        "file": "Qwen3.8-27B-UD-IQ4_XS.gguf",
        "label": "Qwen3.8-27B-UD-IQ4_XS (older)",
        "size_gb": 14.3,
        "min_vram_mb": HIGH_MIN_VRAM_MB,
        "spec": "draft-mtp",
        "effort": _QWEN38_EFFORT,
    },
    {
        "key": "q4_k_m",
        "family": "qwen3.8",
        "file": "Qwen3.8-27B-UD-Q4_K_M.gguf",
        "label": "Qwen3.8-27B-UD-Q4_K_M (older)",
        "size_gb": 16.5,
        "min_vram_mb": HIGH_MIN_VRAM_MB,
        "spec": "draft-mtp",
        "effort": _QWEN38_EFFORT,
    },
    {
        "key": "iq3_xxs",
        "family": "qwen3.8",
        "file": "Qwen3.8-27B-UD-IQ3_XXS.gguf",
        "label": "Qwen3.8-27B-UD-IQ3_XXS (older)",
        "size_gb": 10.9,
        "min_vram_mb": 0,
        "spec": "draft-mtp",
        "effort": _QWEN38_EFFORT,
    },
]

ALL_MODELS = MODELS + LEGACY_MODELS
BY_KEY = {m["key"]: m for m in ALL_MODELS}


def model_files(key: str) -> list:
    """Every file a model needs, as paths. One for most; two for Qwen4."""
    m = BY_KEY[key]
    names = [f["file"] for f in m.get("files", [])] or [m["file"]]
    return [config.MODELS / n for n in names]


def model_present(key: str) -> bool:
    """All of the model's files are here and none is a truncated download."""
    m = BY_KEY[key]
    sizes = {f["file"]: f.get("min_size", 0) for f in m.get("files", [])}
    for path in model_files(key):
        try:
            if path.stat().st_size < sizes.get(path.name, 0):
                return False
        except OSError:
            return False
    return True


def runnable(key: str) -> bool:
    """Present, and the llama.cpp build this machine will launch can load it."""
    if not model_present(key):
        return False
    need = int(BY_KEY[key].get("min_build") or 0)
    if not need:
        return True
    have = llama_build(config.backend("llama"))
    return have == 0 or have >= need      # 0 = could not tell; do not block


def available_models() -> list:
    """Shipped models, plus any legacy one actually on disk."""
    return [m for m in ALL_MODELS if m in MODELS or model_present(m["key"])]


def any_model_present() -> bool:
    """Is there at least one language model to run?"""
    return any(model_present(m["key"]) for m in ALL_MODELS)


_build_cache: dict = {}


def llama_build(backend: str) -> int:
    """The llama.cpp build number of one backend's llama-server. 0 if unknown.

        version: 1.1.1-dev (build 13083, commit 866dc60a3)

    Needed because the in-app updater replaces code, not binaries: an install
    can arrive at this version still carrying a llama.cpp that cannot load
    Qwen4, and finding that out from a failed launch an hour into a job is the
    wrong time.
    """
    if backend in _build_cache:
        return _build_cache[backend]
    exe = config.llama_server_path(backend)
    build = 0
    if exe.exists():
        m = re.search(r"build\s+(\d+)", _run([str(exe), "--version"], timeout=30))
        build = int(m.group(1)) if m else 0
    _build_cache[backend] = build
    return build


def forget_builds() -> None:
    """After the engine has been replaced in place."""
    _build_cache.clear()


def effort_for(key: str, requested: str):
    """The reasoning effort to send for this model, or None to send none.

    None for a model we cannot identify -- a server on a port running
    something we do not know -- because an unknown value is a hard error in
    these templates and leaving it out simply takes the model's own default.
    """
    m = BY_KEY.get(key)
    if not m or "effort" not in m:
        return None
    spec = m["effort"]
    value = spec["alias"].get(requested, requested)
    return value if value in spec["set"] else spec["default"]


def family_key(model_name: str) -> str:
    """Map a served model's file name or alias to one of our keys, or ""."""
    lower = (model_name or "").lower()
    if "qwen4" in lower:
        return "q4_k_xl"
    if "qwen3.8" in lower or "qwen3_8" in lower:
        return "iq4_xs"
    return ""


# Which inference backend to run. CUDA is fastest where it exists; Vulkan is
# the cross-vendor answer -- one binary for AMD, Intel and NVIDIA, integrated
# and discrete, needing nothing installed beyond a current display driver. CPU
# is the last resort and is only usable for very short recordings.
BACKENDS = ("cuda", "vulkan", "cpu")

_probe_cache: dict = {}
_probe_lock = threading.Lock()


def _run(cmd: list, timeout: int = 20) -> str:
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            env=config.child_env(), creationflags=CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def _nvidia_gpus() -> list:
    """[(uuid, total MiB), ...] for every NVIDIA card, in nvidia-smi's order."""
    found = []
    for line in _run(
        ["nvidia-smi", "--query-gpu=uuid,memory.total",
         "--format=csv,noheader,nounits"], timeout=15).splitlines():
        m = re.match(r"\s*(GPU-[0-9a-fA-F-]+)\s*,\s*(\d+)", line)
        if m:
            found.append((m.group(1), int(m.group(2))))
    return found


def _nvidia_vram_mb() -> int:
    """The largest NVIDIA card's VRAM. It used to be the *first* card's,
    which on a two-card machine may be the smaller one."""
    return max((mib for _uuid, mib in _nvidia_gpus()), default=0)


def _vulkan_devices() -> list:
    """Ask the Vulkan build what it can see. Returns [(name, total_mib), ...].

    This is the reliable cross-vendor VRAM read. `Win32_VideoController`'s
    AdapterRAM is a 32-bit field that caps at 4 GB, so it reports 4095 MB for a
    16 GB card; llama-server prints the real figure, and it is the same code
    that will do the allocating.

        Vulkan0: NVIDIA GeForce RTX 3080 (10051 MiB, 9283 MiB free)
    """
    exe = config.llama_server_path("vulkan")
    if not exe.exists():
        return []
    out = _run([str(exe), "--list-devices"], timeout=60)
    found = []
    for line in out.splitlines():
        m = re.search(r"^\s*(\w+\d*):\s*(.+?)\s*\((\d+)\s*MiB", line)
        if m:
            found.append({"id": m.group(1), "name": m.group(2).strip(),
                          "vram_mb": int(m.group(3))})
    return found


def _vulkan_banner() -> dict:
    """`uma` and the matrix-core extension, from ggml's own device banner.

        ggml_vulkan: 0 = AMD Radeon 780M Graphics (AMD proprietary driver)
                       | uma: 1 | fp16: 1 | ... | matrix cores: KHR_coopmat

    `--list-devices` reports memory but not these. llama-bench prints the full
    banner and then exits immediately when the model path does not exist, so
    this costs well under a second and loads nothing.
    """
    exe = config.engine_dir("llama", "vulkan") / "llama-bench.exe"
    if not exe.exists():
        return {}
    out = _run([str(exe), "-m", "__probe_no_such_model__.gguf",
                "-p", "1", "-n", "1", "-r", "1"], timeout=60)
    banner = {}
    for line in out.splitlines():
        m = re.search(r"ggml_vulkan:\s*(\d+)\s*=\s*(.+?)\s*\|\s*uma:\s*(\d)", line)
        if not m:
            continue
        cores = re.search(r"matrix cores:\s*(\S+)", line)
        banner[int(m.group(1))] = {
            "name": m.group(2).strip(),
            "uma": m.group(3) == "1",
            "matrix_cores": cores.group(1) if cores else "",
        }
    return banner


def detect_gpu() -> dict:
    """What is in this machine and which backend to use.

    Cached: it shells out to nvidia-smi and llama.cpp, and it is asked for on
    every page load.
    """
    if _probe_cache:
        return dict(_probe_cache)

    # Serialised. Two threads arriving together would otherwise each spawn the
    # whole probe -- and on a machine with no nvidia-smi that is two subprocess
    # calls with 60-second timeouts apiece.
    with _probe_lock:
        if _probe_cache:
            return dict(_probe_cache)
        return _probe()


def _probe() -> dict:
    gpus = _nvidia_gpus()
    if gpus:
        uuid, vram = max(gpus, key=lambda g: g[1])
        # With more than one card the language model is pinned to the largest
        # (llm.LlamaServer.start): placement sizes the experts against that
        # card alone, and letting llama.cpp spread over every card would
        # place against a total nobody computed.
        info = {"vendor": "nvidia", "backend": "cuda", "vram_mb": vram,
                "device": "NVIDIA GPU", "uma": False, "matrix_cores": "",
                "device_id": "", "device_index": 0,
                "cuda_uuid": uuid if len(gpus) > 1 else ""}
    else:
        devices = _vulkan_devices()
        if devices:
            banner = _vulkan_banner()
            for i, dev in enumerate(devices):
                dev.update(banner.get(i, {"uma": False, "matrix_cores": ""}))
            chosen = _pick_device(devices)
            lower = chosen["name"].lower()
            vendor = ("amd" if any(k in lower for k in ("amd", "radeon", "gfx"))
                      else "intel" if "intel" in lower
                      else "nvidia" if "nvidia" in lower
                      else "other")
            info = {"vendor": vendor, "backend": "vulkan",
                    "vram_mb": chosen["vram_mb"], "device": chosen["name"],
                    "uma": bool(chosen.get("uma")),
                    "matrix_cores": chosen.get("matrix_cores", ""),
                    "device_id": chosen["id"] if len(devices) > 1 else "",
                    "device_index": devices.index(chosen)}
        else:
            info = {"vendor": "none", "backend": "cpu", "vram_mb": 0,
                    "device": "no GPU detected", "uma": False,
                    "matrix_cores": "", "device_id": "", "device_index": 0}

    _probe_cache.update(info)
    return dict(info)


def _pick_device(devices: list) -> dict:
    """Choose between several Vulkan devices.

    A discrete GPU beats an integrated one, always -- never mind what each
    claims to have. A hybrid laptop whose NVIDIA driver is missing or broken
    falls through to the Vulkan path with both adapters visible, and there the
    integrated one advertises a share of system RAM: 31.7 GB on a 48 GB
    machine, which would beat a 16 GB discrete card on size and lose to it on
    every measurement that matters.

    Among devices of the same kind, the largest wins.
    """
    discrete = [d for d in devices if not d.get("uma")]
    return max(discrete or devices, key=lambda d: d["vram_mb"])


def probed() -> bool:
    """True once detect_gpu has run. Lets child_env avoid triggering it.

    The probe spawns children itself, and those children ask for the child
    environment -- consulting detection from inside child_env() without this
    guard is an infinite recursion.
    """
    return bool(_probe_cache)


def needs_coopmat_workaround() -> bool:
    """AMD on Vulkan hard-crashes in the KHR_coopmat path.

    Measured on a Radeon 780M with the AMD proprietary Windows driver:
    whisper-cli dies at the first encoder call with exit 0xC0000409 -- a
    __fastfail, no message, nothing in the log. It is an uncaught vulkan-hpp
    exception, so there is no error to catch and no way to degrade gracefully.
    With GGML_VK_DISABLE_COOPMAT set, the identical command completes in 17s.

    Scoped to AMD deliberately. NVIDIA takes the separate NV_coopmat2 path
    which this flag does not touch, and Intel's Vulkan path works as shipped --
    turning matrix cores off there would cost performance to fix nothing.
    """
    if not _probe_cache:
        return False
    return (_probe_cache.get("vendor") == "amd"
            and _probe_cache.get("backend") == "vulkan")


def _first_available(preferred: str, engine: str) -> str:
    """Fall back down the chain rather than launching something absent.

    Resolved **per engine**, because the two are not shipped in step. If a
    Vulkan whisper build is ever missing from a folder, a non-NVIDIA machine
    should still run the LLM on Vulkan and let transcription fall back to the
    CPU build rather than failing outright.
    """
    resolver = (config.llama_server_path if engine == "llama"
                else config.whisper_cli_path)
    order = [preferred] + [b for b in BACKENDS if b != preferred]
    # All backends ship, so "the CUDA binaries are present" says nothing about
    # whether this machine has an NVIDIA card. Falling back to them on an AMD
    # box would load ggml-cuda.dll, find no device and quietly run on CPU
    # anyway -- slower to start and far harder to diagnose than just choosing
    # the CPU build outright.
    if _probe_cache.get("vendor", "nvidia") != "nvidia":
        order = [b for b in order if b != "cuda"]
    for backend in order:
        if resolver(backend).exists():
            return backend
    return "cpu"


def resolve_backend(engine: str, requested: str = "") -> str:
    """Honour an explicit `gpu.backend` in config.json; otherwise detect.

    On unified memory the **language model** takes the CPU build outright, not
    the Vulkan build with the layers switched off. Those are not the same
    thing: with the Vulkan backend registered the scheduler still routes
    prefill to the integrated GPU, and on an Intel Arc Xe-LPG -- which has no
    matrix units at all -- that is catastrophic. Measured on the same model,
    converted into a real 4-hour job:

                              prefill   generation   4h job
        Intel  Vulkan -ngl 0   1.61       1.36        14.8 h
        Intel  CPU build       9.45       1.60         4.5 h   <- 3.3x
        AMD    Vulkan -ngl 0  33.80       3.15         1.8 h
        AMD    CPU build      26.72       3.73         1.8 h   <- a wash

    Never worse, and on Intel the difference between a working evening and an
    overnight job. **Transcription is unaffected** and stays on Vulkan: whisper
    is a much smaller model and the integrated GPU handles it well.
    """
    detected = detect_gpu()["backend"]        # also primes the vendor cache
    if requested in BACKENDS:
        preferred = requested                 # the operator has pinned it
    else:
        preferred = detected
        if engine == "llama" and detect_gpu().get("uma"):
            preferred = "cpu"
    return _first_available(preferred, engine)


def detect_vram_mb() -> int:
    """Total VRAM of the GPU this machine will use, in MiB. 0 if unknown."""
    return detect_gpu()["vram_mb"]


def placement(key: str, gpu: dict) -> tuple[str, str, int | None]:
    """(--n-gpu-layers, --override-tensor, --n-cpu-moe) for this model here.

    The third is None for a dense model. For a mixture-of-experts model the
    split is by *experts*, not by FFN blocks -- see moe_placement -- and the
    override only keeps the n-gram table off the card.

    What follows was measured on the dense Qwen3.8 and still governs it.

    Two regimes, both measured rather than reasoned about.

    **Dedicated GPU: keep the FFN split.** Section 11.1's approach -- everything
    nominally on the GPU, then push the upper blocks' FFN tensors into system
    RAM -- beats letting llama.cpp fit whole layers, because it keeps attention
    (the bandwidth-sensitive half) resident. Measured on a 10 GB card with a
    10.9 GB model, same VRAM occupied either way:

        llama.cpp auto-fit          2.63 tok/s
        -ngl 99 + FFN override      6.23 tok/s

    2.4x, so the hand-computed regex stays. It is only ever wrong about *how
    much* to offload, and the VRAM figure it works from is trustworthy here.

    **Unified memory: do not offload at all.** The VRAM figure is a fiction --
    a Radeon 780M advertises 18 GB of a 32 GB machine and refuses to allocate
    past about 4 -- so both auto-fit and our own arithmetic size against a
    number that does not exist, and llama-server dies with
    `vk::Queue::submit: ErrorOutOfDeviceMemory`. Even where it fits there is
    nothing to win, because an integrated GPU shares the CPU's memory bus:

        -ngl 0     prompt 33.8 tok/s   generation 3.15 tok/s
        -ngl 15    prompt 21.6 tok/s   generation 3.05 tok/s

    Generation unchanged, prompt processing a third slower. So: the processor.

    Confirmed on Intel too, where it is even more pronounced -- more layers on
    the GPU buy 12% on the prompt and cost 2.8x on generation:

        -ngl 0     prompt 1.61 tok/s   generation 1.36 tok/s
        -ngl 15    prompt 1.67 tok/s   generation 0.87 tok/s
        -ngl 99    prompt 1.80 tok/s   generation 0.48 tok/s

    Offloading would only pay if a call's prompt were more than 21x its output.
    Ours are 6.7x (map) and 1.8x (reduce), so the processor wins every call.

    Two vendors, opposite hardware, same answer: on unified memory the GPU has
    no bandwidth advantage to offer and the split costs synchronisation.

    Note what `-ngl 0` actually does here, because the name misleads. The
    weights live in system RAM, but the Vulkan backend stays registered and the
    scheduler still sends prefill -- the big compute-bound matmuls -- to the
    GPU. Measured on a dedicated card, same model, prefill only:

        Vulkan build, -ngl 0    40.4 tok/s
        CPU-only build          16.8 tok/s

    So this is a hybrid, not a retreat to the processor: generation on the CPU
    where the memory bus decides it, prefill on the GPU where compute does.
    That is why it wins on both counts.
    """
    if BY_KEY.get(key, {}).get("moe"):
        return moe_placement(key, gpu)
    if gpu.get("uma"):
        return "0", "", None
    return "99", offload_regex(key, gpu["vram_mb"]), None


# The n-gram table (shard 2, 10.7 GiB) is a lookup, not a matmul: it stays in
# system RAM -- read from disk on demand -- wherever the rest goes.
MOE_TABLE_OVERRIDE = "per_layer_token_embd=CPU"


def moe_cpu_layers(key: str, vram_mb: int, ctx_size: int = 0) -> int:
    """How many layers' routed experts stay in system RAM on this card.

    `--n-cpu-moe N` keeps the experts of blocks 0..N-1 in RAM. Everything that
    is not a routed expert -- attention, the shared expert, the router, the
    MTP head -- always goes on the card; that is the fixed cost. Whatever room
    remains after it and the reserve holds whole layers of experts.

        at ctx 32768:  16 GB card -> 22 in RAM (measured best);  8 GB -> 37
        at ctx 65536:  16 GB card -> 24 in RAM;                  8 GB -> 39
    """
    layers = int(BY_KEY[key].get("moe_layers") or 0)
    if vram_mb <= 0:
        return layers
    room = vram_mb - MOE_RESERVE_MIB - moe_fixed_mib(ctx_size or _ctx_size())
    on_gpu = max(0, min(layers, int(room // MOE_LAYER_MIB)))
    return layers - on_gpu


def moe_placement(key: str, gpu: dict) -> tuple[str, str, int | None]:
    """Placement for a mixture-of-experts model.

    Unified memory and cards too small for the fixed part run on the
    processor: an integrated GPU has no bandwidth to offer (see placement),
    and a card that cannot hold the attention would page.

    With 3B active parameters the processor is a reasonable home: on this
    Ryzen 9 3900X with every expert in RAM, generation still ran at 29 tok/s
    with a 16 GB card doing only the attention.
    """
    layers = int(BY_KEY[key].get("moe_layers") or 0)
    # Below this the fixed part itself does not fit, and the processor is
    # better than a card that pages.
    if gpu.get("uma") or gpu.get("vram_mb", 0) < moe_fixed_mib(_ctx_size()) + 1024:
        return "0", "", None
    return "99", MOE_TABLE_OVERRIDE, moe_cpu_layers(key, gpu["vram_mb"])


def choose_key(vram_mb: int) -> str:
    """The model this machine should use by default.

    The first in ALL_MODELS order that is on disk, loadable by this machine's
    llama.cpp build, and whose VRAM threshold this card clears. Qwen4 has no
    threshold -- it is placed to fit (moe_placement) -- so wherever it is
    present and the engine is new enough, it wins.

    A unified-memory GPU never gets a large *dense* model, whatever it
    advertises: the figure is a share of system RAM, not a budget (a Radeon
    780M reports 18 GB on a 32 GB machine). A MoE model runs on the processor
    there with 3B active parameters, which is exactly what that machine wants.
    """
    # Only files that are actually here, and that this engine can load.
    # Defaulting to a model that will not load fails at the LLM stage, an
    # hour in.
    here = [m for m in ALL_MODELS if runnable(m["key"])]
    if not here:
        return MODELS[0]["key"]           # nothing usable; report the default
    uma = detect_gpu().get("uma")
    for model in here:
        if model.get("moe"):
            return model["key"]
        if uma:
            continue
        if vram_mb >= model["min_vram_mb"]:
            return model["key"]
    # A dense model only: the smallest is the one that will cope.
    return min(here, key=lambda m: m["size_gb"])["key"]


def resolve_key(requested: str, vram_mb: int | None = None) -> str:
    """Honour an explicit choice; fall back to detection for 'auto' or junk."""
    if requested in BY_KEY:
        return requested
    if vram_mb is None:
        vram_mb = detect_vram_mb()
    return choose_key(vram_mb)


def model_path(key: str):
    """The file llama.cpp is given: the first shard where there are two."""
    return config.MODELS / BY_KEY[key]["file"]


def model_gib(key: str) -> float:
    """The weights' real size in GiB, measured from the file where possible.

    The table's `size_gb` figures are decimal gigabytes -- bytes / 1e9, which
    is how model files are advertised -- while `vram_mb / 1024` is GiB. Mixing
    them overstated every model by 7% and offloaded more than it had to: on a
    16311 MiB card Q4_K_M was pushed to twelve FFN blocks where six is enough,
    and the whole measured cost of the High Quality default in BUILD_NOTES 9v
    is the offload. Stat the file so the number is neither unit-confused nor
    stale when a file is replaced.
    """
    path = model_path(key) if key in BY_KEY else None
    if path is not None and path.exists():
        return path.stat().st_size / float(2 ** 30)
    return BY_KEY[key]["size_gb"] * 1e9 / float(2 ** 30)


def offload_regex(key: str, vram_mb: int) -> str:
    """How much of the FFN stack has to live in system RAM on this card.

    Section 11.1 hard-codes a regex for layers 40-63, which was written for a
    16 GB card and is simply wrong on any other. Computing it from the measured
    VRAM and the actual file size is the same idea, applied honestly: keep
    everything on the GPU that fits, and push down only the excess.
    """
    if vram_mb <= 0:
        # No GPU information. Assume the worst rather than failing to allocate.
        return _regex_for(40)

    # Both sides in GiB. See model_gib: they used not to be.
    available = vram_mb / 1024.0
    size = model_gib(key)
    deficit = (size + OVERHEAD_GIB) - available
    if deficit <= 0:
        return ""

    per_layer = size * FFN_FRACTION / NUM_LAYERS
    layers = min(NUM_LAYERS, int(deficit / per_layer) + 1)
    return _regex_for(NUM_LAYERS - layers)


def _regex_for(first_layer: int) -> str:
    """Offload the FFN tensors of `first_layer`..63.

    Written as an explicit alternation rather than a character-class range.
    Ranges like `[4-6][0-9]` silently include layers that do not exist and
    exclude ones that do, and the failure is a quiet performance loss.
    """
    first = max(0, min(first_layer, NUM_LAYERS - 1))
    numbers = "|".join(str(n) for n in range(first, NUM_LAYERS))
    return r"blk\.(%s)\.ffn_.*=CPU" % numbers


def describe(vram_mb: int) -> dict:
    """Everything the UI needs to show and explain the model choice."""
    recommended = choose_key(vram_mb)
    gpu = detect_gpu()
    external, port = config.external_llm()
    return {
        "vram_mb": vram_mb,
        # What this card suggests, which is what the note under the dropdown
        # explains. Kept separate from `selected`: the two differ exactly when
        # the user has chosen a port, and the note should still say what the
        # detection found rather than fall silent.
        "recommended": recommended,
        "selected": "external" if external else recommended,
        "external": {"enabled": external, "port": port},
        "vendor": gpu["vendor"],
        "device": gpu["device"],
        # Reported per engine: they are not shipped in step, so a machine can
        # legitimately run the language model on Vulkan and transcribe on CPU.
        "llm_backend": config.backend("llama"),
        "whisper_backend": config.backend("whisper"),
        "models": [
            {
                "key": m["key"],
                "label": m["label"],
                "available": runnable(m["key"]),
                "size_gb": m["size_gb"],
            }
            for m in available_models()
        ],
    }
