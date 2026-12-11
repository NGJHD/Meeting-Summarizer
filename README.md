# Meeting Summariser

<img width="895" height="468" alt="Meeting Summarizer" src="https://github.com/user-attachments/assets/25474576-1057-42e0-8076-e8a600d38cfa" />

A fully offline Windows app that turns a long meeting recording into a Markdown summary, minutes, or both, plus the full transcript. It is built for 3–5 hour recordings: unzip it, double-click `run.bat`, and load an MP3.

- **Offline.** Speech recognition, speaker detection and the summary all run on this machine. Nothing is uploaded.
- **Who said what.** Speakers are detected automatically. Play the three longest things each one said, type their names, and the document is tagged with them.
- **Consistent.** Processing the same recording twice gives the same speakers.
- **Summary, minutes or both.** Every output comes with the full speaker-attributed transcript.
- **Fits your hardware.** It runs on a 16 GB or 8 GB graphics card, or on the processor alone.
- **No setup.** There is no installer and no Python to install. Copy the folder to another PC and it works.

## Usage

### Getting started

1. Download **`Meeting-Summariser-vX.Y.Z-full.zip`** from the latest release and unzip it
2. Double click on `DOWNLOAD_MODELS.bat`

The full zip carries the app, the Python runtime and every inference binary, so step 2
only has to fetch the models. It needs internet access; nothing after it does.

After that, you can just copy the entire folder (about 40GB with the models) to other machines and it should work.

Then, double-click `run.bat` and the UI will open ready for you to load your meeting's MP3 recording.

### What it needs

Windows 11. The language model is Qwen4-35B-A3B (UD-Q4_K_XL), a mixture-of-experts
model that the app places to fit whatever graphics card it finds: as many layers' experts
on the card as fit, the rest in system RAM.

| Graphics card | System RAM | Language model speed |
|---|---|---|
| 16GB | 24GB or more | full speed |
| 8GB | 32GB or more | roughly 60% of that |
| none, or integrated | 32GB or more | runs on the processor |

If no discrete GPU is detected, CPU will be used instead of the iGPU.

On an RTX 50-series card the first job takes about three minutes longer: the shipped
llama.cpp is the CUDA 12.4 build, and the NVIDIA driver compiles its kernels for the newer
card once and caches them. The CUDA 13 build would avoid that, at the price of requiring
a newer driver than most machines have.

All of this is detected at startup; there is nothing to configure. `bin\` carries one
folder per backend and the right pair is chosen per engine.

#### Using a language model you already run

The Model dropdown has a second entry, **Port**. Choose it and a port box appears; the
app then sends every language-model call to a llama-server already running on this
machine at `127.0.0.1` on that port, and loads nothing of its own. The default is 9931,
which is the port llama-server is moving its own default to.

That server stays yours. The app never starts it, never stops it, and never kills it on
cancel — so start it before pressing Process, and expect it to hold its video memory for
the whole job, including while the recording is being transcribed.

The choice is remembered. It is also the only way to run this app without the language
model, which is 36 GB of the download in two files: with Port selected, `run.bat` stops
asking for it.

## For Developers

### Design constraints

Three decisions shape everything else:

- **No PyTorch, anywhere.** All inference happens in prebuilt native binaries called over
  subprocess or HTTP, or in ONNX models under onnxruntime. That is why diarization is
  sherpa-onnx rather than pyannote.audio, and why word alignment is an ONNX export of
  wav2vec2 rather than WhisperX.
- **Nothing outside the app folder.** No `%APPDATA%`, no registry. Copy the folder to
  another drive and it works unchanged; delete it and nothing is left behind.
- **No internet at runtime.** No CDN, no fonts, no telemetry. The server binds to
  `127.0.0.1` only. The one exception is the *Check for updates* button, which runs only
  when pressed.

### Pipeline

```
Audio file
 └─> ffmpeg                    → 16kHz mono WAV
      ├─> whisper.cpp (GPU)    → words
      │    └─> wav2vec2 (CPU)  → when each word was actually said
      └─> sherpa-onnx (CPU)    → speaker turns
           └─> merge           → speaker-attributed transcript
                └─> chunk      → ~10k-token windows
                     └─> map / group reduce / reduce (Qwen4-35B-A3B)
                          └─> output\<meeting>\<meeting>_summary.md
```
### Layout

| Path | |
|---|---|
| `server/` | FastAPI orchestrator — stages, jobs, SSE progress, cancellation |
| `web/` | Frontend. Plain HTML/CSS/JS, no build step, no npm |
| `prompts/` | The map / group-reduce / reduce prompts, as plain text |
| `config.json` | Every tunable. There is deliberately no settings screen. Not in the repository: the defaults live in `server/config.py`, and the release zips carry them written out in full |
| `run.bat` | Preflight checks, port selection, starts the server, opens the browser |
| `DOWNLOAD_MODELS.bat` | Fetches ~40 GB of models and every per-backend binary. Resumable, size-verified, safe to re-run; replaces a llama.cpp too old for the model |

`bin/`, `models/` and `runtime/` are not in the repository — they are the shipped payload,
fetched by `DOWNLOAD_MODELS.bat` or copied with the release. The one exception is
`tools/export_align_onnx.py`, which is tracked: the alignment model cannot be rebuilt
without it, and it needs a PyTorch install the app deliberately does not have.

### Releases

Each release carries two zips, and they are not variants of the same thing.

| Asset | Size | For |
|---|---|---|
| `Meeting-Summariser-vX.Y.Z-full.zip` | ~1.5 GB | **A first install.** The app, the Python runtime, ffmpeg, every inference binary and the four small models — the exact set that was tested |
| `Meeting-Summariser-vX.Y.Z.zip` | ~190 KB | The update payload — what *Check for updates* downloads |

Two models are too big to ship and are all `DOWNLOAD_MODELS.bat` still has to fetch: the
language model, whose two files (24.7 and 11.5 GB) are each far past GitHub's 2 GB
per-asset limit, and Whisper large-v3-turbo, which would take the bundle past it. The four smaller ones — the
voice activity detector, the two speaker models and the word aligner — are in the zip.
The aligner is the large one of those at 360 MB, but it deflates to 220 MB and the app
produces visibly worse summaries without it, so it travels.

*About → Check for updates* takes the small zip and replaces the code in place, leaving
`bin/`, `models/`, `runtime/` and your `config.json` alone. It deliberately never takes
the full bundle — that would turn a 190 KB update into 1.5 GB, and it would overwrite
`runtime\python.exe`, the interpreter the running app is executing from.

If you cloned the source rather than taking the full zip, `DOWNLOAD_MODELS.bat` fetches
the runtime, ffmpeg and the binaries too. One of them is this project's own:
whisper.cpp publishes no Vulkan build for Windows, so `bin\whisper-vulkan\` is built
from source and hosted on this repository's releases rather than expecting anyone to
install a C++ toolchain. The word aligner is hosted the same way and for the same reason:
torchaudio ships PyTorch weights and no ONNX, so `tools/export_align_onnx.py` converts it
once. Both are prereleases, deliberately — *Check for updates* reads GitHub's "latest
release", and an asset-only release published normally would mask the real one. If you
would rather build either yourself, the recipes are in `BUILD_NOTES.md`.

### Documentation

- **`CLAUDE.md`** — the specification. Every design decision, and why.
- **`BUILD_NOTES.md`** — what was actually measured: every flag that turned out not to
  exist, every trap found the hard way, and the numbers behind each choice. It ends with
  *What this codebase keeps teaching*, five patterns that each cost a day's work more
  than once — worth reading before changing the updater, the frontend cache headers, or
  anything that clusters.

### Licence

**MIT** — see [`LICENSE`](LICENSE). That covers the source here: `server/`, `web/`,
`prompts/`, the batch files and the documentation.

It does not cover what `DOWNLOAD_MODELS.bat` fetches into `bin/`, `models/` and
`runtime/`. Those keep their own licences and are listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) — all permissive, with two things
worth knowing if you pass the assembled folder on:

- **ffmpeg is the LGPL v3 build, chosen deliberately over the GPL one.** It does
  everything this app needs, and avoids placing GPL obligations on anyone you give the
  folder to.
- **The speaker-embedding model is CC-BY-4.0**, which requires attribution to NVIDIA.
  `THIRD_PARTY_NOTICES.md` provides it, so keep that file with the folder.
