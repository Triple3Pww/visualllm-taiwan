# Wav2Lip server setup

1. Clone the upstream weights + code (architecture is clean-lineage IIIT Hyderabad):
   `git clone https://github.com/Rudrabha/Wav2Lip.git vendor_src`
2. Copy the files this server needs into `vendor/` (NOT the whole repo -- we only need the model
   definition and the mel-spectrogram math; the CLI `inference.py` and `face_detection/` (S3FD) are
   replaced by this server's own render loop and the mediapipe prep step, `prep/detect_face.py`):
   - `vendor_src/audio.py` -> `vendor/audio.py`
   - `vendor_src/hparams.py` -> `vendor/hparams.py`
   - `vendor_src/models/wav2lip.py` -> `vendor/models.py` (flatten the package)
   - `vendor_src/models/conv.py` -> `vendor/conv.py` (models.py imports `from .conv import ...` --
     easy to miss since it's one directory up in the original repo)
   - Add an empty `vendor/__init__.py` so `vendor` is importable as a package.

   **One patch needed, not upstream:** `vendor/audio.py`'s `_build_mel_basis()` calls
   `librosa.filters.mel()` with positional args, which upstream's pinned `librosa==0.7.0` accepts
   but librosa>=0.10 (the only installable version on a modern Python/CUDA stack -- torch==1.1.0 is
   not installable here) rejects (`TypeError: mel() takes 0 positional arguments`). Fixed by naming
   the args (`sr=`, `n_fft=`) -- same values, just keyword instead of positional. Already applied in
   the committed `vendor/audio.py`; re-apply if you re-vendor from a fresh clone.

3. Download a checkpoint into `local_services/wav2lip_server/checkpoints/` (gitignored, not
   committed -- ~140MB):
   `python -m pip install gdown`
   `python -m gdown "https://drive.google.com/uc?id=15G3U08c8xsCkOqQxE38Z2XXDnPcOptNk" -O checkpoints/wav2lip_gan.pth`

   **Packaging note (found during setup, worth knowing):** the file behind that ID is a
   **TorchScript-scripted module** (`torch.jit.load(...)` gives a `RecursiveScriptModule`), NOT the
   plain `{"state_dict": ...}` dict the original repo's `inference.py::load_model` expects (Google
   Drive files drift over the years; this is what's live there now). It's still fully usable --
   calling it directly with `(mel_batch[B,1,80,16], img_batch[B,6,96,96])` returns the expected
   `[B,3,96,96]` predicted face, verified against the vendored architecture's shapes. `app.py`'s
   engine tries `torch.jit.load()` first and falls back to `Wav2Lip()` + `load_state_dict()` (using
   the vendored `models.py`/`conv.py`) if a future checkpoint turns out to be the plain-dict format
   instead -- so either packaging works without code changes.

   Non-GAN fallback (if `wav2lip_gan.pth`'s quality/artifacts are worse than plain Wav2Lip):
   `python -m gdown --fuzzy "https://drive.google.com/drive/folders/153HLrqlBNxzZcHi17PEvP09kkAfzRshM" -O checkpoints/wav2lip.pth`
   (folder link -- open it and grab the single `.pth` inside if `--fuzzy` doesn't resolve it
   directly).

4. `pip install -r requirements.txt` (into whichever Python env runs the pipeline -- this repo's
   system Python, not a separate conda env, matching how `tts/xtts-server/` was set up).

License: Wav2Lip's checkpoints are research-only (LRS2 dataset terms) -- already accounted for in
the NCU handoff's licensing table (docs/NCU-CLEAN-LINEAGE-HANDOFF.md Sec 1b, in the source repo).
