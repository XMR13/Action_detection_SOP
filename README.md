# Action Detection SOP (Roll Wrapping)

On-prem computer vision pipeline for roll-wrapping SOP review, built for Jetson deployment and a filesystem-first review workflow.

## Current State

- Working pipeline: roll-in-ROI sessions, cleaning/labeling checks, evidence clips, daily reports, FastAPI review website, and Jetson-to-web uploader.
- Runtime profile: `roll_sop_v1`, the only supported session workflow for the moved CCTV viewpoint.
- Current `roll_sop_v1` target checks: `cleaned`, `labeled`, and `overall_status`.
- Separate safety flow: helmet alerts are independent website alert records, not part of roll `overall_status`.

### Blue rolls completed upstairs

The first-floor roll SOP does not apply to rolls with blue outer covering; their
wrapping SOP was completed upstairs. `roll_sop_v1` can exclude these rolls before
sessionization with `--exclude-blue-rolls`. The opt-in rule measures blue pixels
inside each detected roll box on the raw camera frame. Its default minimum blue
fraction is `0.30` and can be set with `--blue-roll-min-fraction`. Detections
that do not meet the threshold continue through normal SOP review. The run
configuration records the threshold and exclusion counts.

The initial color range was checked against three blue-roll screenshots from
Camera 16 RW3. Validate on recorded blue and non-blue rolls, including lighting
changes and occlusions, before enabling it on the live worker. The existing
session start/end timing handles short color misses; a sustained miss can still
create a session. This rule does not change existing review records.

### Roll exit delay and occlusion

`roll_sop_v1` starts after three seconds of consecutive roll detections inside the ROI and closes
after five seconds of consecutive missed roll detections by default. A valid
roll detection resets the exit delay, keeping short operator occlusions within
one session. Timing is counted in analyzed frames at the configured analysis FPS.
Use `--end-s 8` to allow longer occlusions. An explicit `--end-s` takes priority
over a profile file's `session_end_seconds`, which takes priority over the default.

A longer delay also postpones finalization and can merge successive rolls when
the detection gap between them is shorter than the delay. Validate small-roll
occlusions and closely spaced rolls on the target camera before accepting the
setting. Restart the deployed worker after updating its source or arguments.

### Roll-only runtime

The operator-based engine and its ROI dwell/session helmet settings have been
removed. `Scripts/run_sop_mvp.py` now runs roll sessions by default;
`--sop-profile roll_sop_v1` remains valid for existing deployment commands.
A JSON path supplied to `--sop-profile` configures roll timing only.

Remove `roi_dwell_seconds` from timing profiles and remove `roi_dwell_*`,
`roi_min_person_height`, `helmet_s`, `helmet_max_gap`, `min_person_height`,
`skip_helmet`, and `require_helmet_class` from run configs or corresponding CLI
flags. These obsolete settings are rejected rather than silently ignored.
Keep person/helmet labels and `head_top_frac` when using independent safety alerts.

Historical operator sessions and their evidence/reviews remain readable in the
website, but new operator metadata uploads, review changes, and automatic
approval are disabled. Deploy the runner and website together after reviewing
any pending historical uploads in the uploader spool. Existing roll artifacts
and review storage require no migration for this cleanup.

## Requirements

- Python `3.10`
- Dependency manager: `uv`
- Deployment target: Jetson Orin NX / JetPack `6.x+`

### Jetson runtime environment

Laptop development uses `uv`, but the Jetson runtime must keep the CUDA,
TensorRT, NumPy, OpenCV, and CUDA Python packages supplied for its JetPack
installation. Do not run `uv sync` or install this project's desktop
`pyproject.toml` on the Jetson.

After cloning the repository on the Jetson, create a Python 3.10 virtual
environment that can see the JetPack system packages:

```bash
bash Scripts/setup_jetson_env.sh
source .venv/bin/activate
```

The setup script uses `python3 -m venv --system-site-packages`, does not install
packages, and runs `Scripts/check_jetson_runtime.py`. The check requires Python
3.10, NumPy, OpenCV, TensorRT, CUDA Python runtime bindings, and `trtexec` to be
visible inside the environment. `ffmpeg` is reported as optional unless checked
with `--require-ffmpeg`.

To recheck an existing Jetson environment without recreating it:

```bash
source .venv/bin/activate
python -m Scripts.check_jetson_runtime
```

`requirements-jetson.txt` intentionally contains no NVIDIA/CV packages. Add
only application-level dependencies that have been shown to be missing on the
target; do not use it to replace packages managed by JetPack.

The model and machine-specific files are git-ignored and must be transferred
separately. For the current roll SOP bring-up, provide the candidate ONNX model,
matching `configs/metadata_roll_sop_v1.yaml`, recorded validation footage, and
later the production ROI/runtime config. Build the `.engine` on the target
Jetson rather than transferring an engine built on the laptop.

## Important Files

- Runner: `Scripts/run_sop_mvp.py`
- Web review server: `Scripts/run_web_mvp.py`
- Uploader: `Scripts/sop_uploader.py`
- Frame extraction: `Scripts/extract_frames_for_labeling.py`
- Auto pre-annotation: `Scripts/auto_annotate_person_coco.py`
- Current PPE metadata: `configs/metadata_PPE.yaml`
- Next roll SOP metadata: `configs/metadata_roll_sop_v1.yaml`
- Roadmap: `plan.md`
- Domain terms: `CONTEXT.md`
- SOP status rules and `UNKNOWN` diagnosis: `docs/sop_status_decisions.md`

## Current MVP Run

Prepare ROI once per camera:

```bash
python3 -m Scripts.calibrate_roi \
  --video path/to/video.mp4 \
  --out configs/roi.json
```

Run roll SOP with a roll-capable model and its matching class metadata:

```bash
python3 -m Scripts.run_sop_mvp \
  --video path/to/video.mp4 \
  --roi configs/roi.json \
  --model Models/roll_sop_v1.onnx \
  --metadata configs/metadata_roll_sop_v1.yaml
```

Config-file mode is preferred for repeatable runs:

```bash
python3 -m Scripts.run_sop_mvp --config configs/run_sop_mvp.json
```

## Labeling Workflow

Extract screenshots from long videos at a coarse rate first:

```bash
python3 -m Scripts.extract_frames_for_labeling \
  --video path/to/video_01.mp4 \
  --out-dir datasets/roll_sop_v1/frames/video_01 \
  --target-fps 0.2 \
  --dedupe-threshold 2.0
```

Pre-annotate `person` and `helmet` with the current PPE model:

```bash
python3 -m Scripts.auto_annotate_person_coco \
  --images-dir datasets/roll_sop_v1/frames/video_01 \
  --out datasets/roll_sop_v1/frames/video_01/auto_coco.json \
  --model Models/yolo10s-PPE.onnx \
  --metadata configs/metadata_PPE.yaml \
  --label person \
  --label helmet
```

In CVAT, manually add the remaining classes:

- `roll`
- `cleaning_cloth`
- `label`

The next training contract is:

```text
datasets/roll_sop_v1/
Models/roll_sop_v1.onnx
configs/metadata_roll_sop_v1.yaml
```

## Output Paths

- Session artifacts: `data/sessions/YYYY-MM-DD/session_<id>/`
- Daily reports: `data/reports/YYYY-MM-DD/`
- Evidence clips: `data/sessions/YYYY-MM-DD/session_<id>/evidence/*.mp4`
- Final session evidence video: `data/sessions/YYYY-MM-DD/session_<id>/evidence/session.webm`
- Uploader spool: `data/uploader_spool/{pending,done,dead}/`
- Helmet alerts: `data/alerts/YYYY-MM-DD/<alert_uid>/`
- Optional helmet diagnostics: `data/diagnostics/helmet/YYYY-MM-DD/run_*.jsonl` (enable with `--helmet-alert-diagnostics`; total storage defaults to 128 MiB).
- Summarize diagnostic runs read-only with `python -m Scripts.analyze_helmet_diagnostics data/diagnostics/helmet/` (use `--max-tracks 0` to print every aggregated track).

## One video for session review

AI-box installation and acceptance: [session_video_deployment.md](docs/session_video_deployment.md).

New sessions save and upload **one final evidence video**,
`evidence/session.webm`, instead of separate event clips. It contains the same
short event windows, in chronological order, with overlapping frames included
once. Unsaved time between events is skipped; this is not a continuous recording
of the entire roll session. `--no-evidence` disables this video.

The player shows brief Indonesian step captions: `Roll masuk`,
`Pembersihan selesai`, `Label terpasang`, and `Roll keluar`. Event buttons seek
inside the same video. Forced end-of-stream uses `Perekaman selesai`. Captions
follow the existing engine findings and do not change SOP scoring or impose a
cleaning/labeling order. Their positions are saved in `evidence.json`.

A single CPU worker encodes directly from the buffered event frames using
OpenCV VP8/WebM, avoiding a four-video decode/merge pass. The queue is bounded to
128 pending frames; it fails explicitly if encoding cannot keep up. The video
and manifest are verified and finalized before the session checklist is
published for upload. Capture does not wait for encoding at each event or
session boundary; shutdown drains the worker. Encoding still uses CPU/RAM and
requires target performance validation. A stream-size change fits subsequent
frames into the initial evidence canvas while preserving aspect ratio.

The capture host needs OpenCV VP8/WebM encoder support. The web host serves the
uploaded video directly: no combined-video generation or additional playback
cache is needed. Older multi-clip sessions remain readable using their existing
controls; no historical evidence is automatically converted or deleted. Optional
full-session recording remains a separate explicitly enabled output.

One file does not guarantee a smaller payload: codec and quality settings matter.
The [simulated benchmark](docs/session_evidence_benchmark.md) compares previous
MP4 output, an equal-codec four-WebM control, and the final single-WebM pipeline.
It includes preparation, capture submission, decoding, size, and upload metrics.
Run a bounded target pilot with `python -m Scripts.benchmark_session_evidence
--out-dir /tmp/session-evidence-benchmark --repeats 1`, then verify a real completed
roll and readable cloth/label detail in the deployed browser. The retention
script recognizes the final WebM as source evidence using the existing evidence
age; no cleanup schedule or day counts are changed.

Helmet alerts keep a separate timer for each person matched by bounding-box IoU.
The default remains 10 seconds of qualifying observations, with helmet confidence
thresholds of 0.15 and 0.35. Repeated helmet evidence in at least half of the
bounded recent window, including two hits in the recovery tail, suppresses a
pending alert; one isolated detection cannot cancel its timer. Episode
recovery requires at least two consecutive helmet observations, even when
the configured duration rounds to one sample at low analysis FPS. Brief person
detection gaps pause the count and expire helmet history after `max_gap_frames`;
absence for `absence_seconds` drops the evidence track. Up to 32 cooldowns are
retained by normalized bounding-box position for returning matched people;
another person elsewhere can start their own timer. A source-time/wall-clock
gap longer than the greater of `absence_seconds` or 1.5 analysis intervals,
or a resolution change, resets pending evidence. Normal low-FPS sampling
therefore does not reset the timer.

A person box touching the top or sides within the larger of 2 pixels or 0.2%
of the image dimension is treated
as having an unobservable head region: it contributes no no-helmet evidence and
clears its pending timer. Cropping alone does not rearm an already-emitted alert.
Bottom-clipped legs remain eligible when the estimated
head band is inside the image. This geometry guard cannot detect every occluded
head or torso-only box away from an edge. Person detections still serve the roll
pipeline, and existing diagnostic flags expose `head_visible` and
`head_region_cropped` decisions for review.

Legacy `--helmet-alert-roi` JSON files without calibration `frame_size` remain
supported. Their polygon points stay in stream pixel coordinates; the worker
attaches the current decoded image dimensions for head-visibility checks and
refreshes them on resolution changes. These files do not auto-rescale when the
stream changes size; re-save them with calibration dimensions to enable scaling.

Each session `checklist.json` includes `session_uid`, used by the web API and uploader for idempotent sync.

## Web Review

Website dates follow the **date the shift starts**, in **WIB (UTC+7)**:
Shift 1 runs 07:30–15:29, Shift 2 runs 15:30–23:29, and Shift 3 runs
23:30–07:29 the next day. For example, a session at **03:00 on 4 October**
appears under **3 October, Shift 3**. Date filters, dashboard totals, session
and helmet-alert details, and website CSV exports all follow this rule.
Actual timestamps remain visible in WIB; original artifact paths stay intact.
Sessions crossing a shift boundary use the shift with the largest time overlap
(ties go to the earlier shift). The current shift day changes at 07:30 WIB.
See [the API date rules](docs/web_mvp_api_contract.md#shift-dates-and-actual-timestamps)
for historical-record fallbacks and storage-date fields. Runner filesystem
daily reports retain their calendar-date grouping; use website exports for
shift-date reporting.

Run the review website:

```bash
SOP_ADMIN_USERNAME=admin \
SOP_ADMIN_PASSWORD=your_password \
uv run python -m Scripts.run_web_mvp --host 0.0.0.0 --port 8000 --data-dir data
```

Open:

```text
http://<WEB_SERVER_IP>:8000/
```

## Jetson Sync

One-shot upload:

```bash
python3 -m Scripts.sop_uploader \
  --server http://<WEB_SERVER_IP>:8000 \
  --data-dir data
```

Continuous sync:

```bash
python3 -m Scripts.sop_uploader \
  --server http://<WEB_SERVER_IP>:8000 \
  --data-dir data \
  --watch \
  --poll-s 5 \
  --retry-wait-s 2 \
  --retry-backoff 2 \
  --retry-wait-max-s 120 \
  --max-attempts 0
```

## Operations

For a same-host live pilot, install the RTSP worker and review website as
systemd services using [deploy/systemd/README.md](deploy/systemd/README.md).
The installer keeps RTSP and website credentials outside the unit files and
does not modify Python dependencies or lockfiles. The retention cleanup
timer (`action-sop-retention.timer`) is installed with
`--component retention --data-dir /var/lib/action-sop/roll_sop_v1`
(included in `--component all`); see Retention cleanup below.

Ops summary endpoint:

```text
GET /api/admin/ops
```

The ops payload includes disk health fields:

- `disk.health.status`: `ok`, `warning`, or `critical`
- default warning threshold: `disk.health.used_pct >= 75`
- default critical threshold: `disk.health.used_pct >= 85`
- tune with `--disk-warning-used-pct` / `--disk-critical-used-pct`

Retention cleanup:

`action-sop-retention.timer` runs the cleanup every 10 minutes (install
with `sudo bash Scripts/install_systemd_services.sh --component retention --data-dir /var/lib/action-sop/roll_sop_v1 --start`;
pass the same `--data-dir`, `--service-user`, and `--python-bin` used
for the original RTSP/web install, since the installer otherwise
defaults the data directory to `<project>/data/roll_sop_v1` and
creates/chowns that folder in the repository).
Each run applies the age-based `retention:` policy from
`configs/retention.yaml`, then, if free space is below
`storage.min_free_gb` (3 GB by default), deletes the oldest day's video
files until the floor is reached again. Only `.webm`/`.mp4` files under
`sessions/<date>/` and `alerts/<date>/` are deleted; JSON records,
thumbnails, and folders are kept forever, and the newest
`storage.min_keep_days` dates (today and yesterday by default) are
never touched. If free space is still below the floor after all
candidate days, the script exits with code 3 and the unit shows as
FAILED; records are never deleted as a fallback. Logs are in
`journalctl -u action-sop-retention.service`, and each applied run
writes `<data-dir>/_retention/last_run.json`. Dry run (deletes
nothing) and manual apply:

```bash
python3 -m Scripts.cleanup_retention --config configs/retention.yaml --data-dir /var/lib/action-sop/roll_sop_v1
python3 -m Scripts.cleanup_retention --config configs/retention.yaml --data-dir /var/lib/action-sop/roll_sop_v1 --apply
```
