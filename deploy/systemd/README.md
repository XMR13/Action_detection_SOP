# Systemd services — same-host live pilot

This deployment slice runs the TensorRT RTSP worker and FastAPI review website
on one machine with one shared data directory:

```text
RTSP camera -> action-sop-rtsp.service -> shared data -> action-sop-web.service -> browser
```

This is the fastest two-service pilot. The planned separate web-server topology
also needs `Scripts.sop_uploader` on the Jetson; these two units alone do not
transfer artifacts between machines.

## Install

The Jetson environment and TensorRT engine must already be working. From the
repository root:

```bash
sudo bash Scripts/install_systemd_services.sh \
  --service-user "$(id -un)"
```

The installer:

- renders units into `/etc/systemd/system/`
- creates protected configuration under `/etc/action-sop/`
- preserves existing environment files on reinstall
- does not enable or start any unit until explicitly requested

No Python packages, `pyproject.toml`, or `uv.lock` are changed.

## Configure

Edit the RTSP source, friendly camera label, engine, metadata, and ROI:

```bash
sudoedit /etc/action-sop/rtsp.env
```

Set `SOP_HELMET_ALERT_CAMERA_ID` to the operator-facing camera name (for
example, `Camera 16 RW3`). Keep the RTSP URL in `SOP_RTSP_URL`; it is not a
display label.

Edit the website credentials and bind settings:

```bash
sudoedit /etc/action-sop/web.env
```

Both services read the same data root from:

```bash
sudoedit /etc/action-sop/common.env
```

Keep the RTSP URL and web password out of shell history and unit files. The
installer creates the environment files as root-owned and service-group-readable
with mode `0640`.

After configuration, rerun the installer with `--start`. Existing environment
files are preserved; the command validates placeholder credentials, enables
both units for boot, starts the web service, then starts the RTSP worker:

```bash
sudo bash Scripts/install_systemd_services.sh \
  --service-user "$(id -un)" \
  --start
```

## Start and verify

Validate the rendered unit syntax on the target machine:

```bash
sudo systemd-analyze verify \
  /etc/systemd/system/action-sop-rtsp.service \
  /etc/systemd/system/action-sop-web.service
```

Start the web service first, then the RTSP worker:

```bash
sudo systemctl start action-sop-web.service
curl http://127.0.0.1:8000/api/health

sudo systemctl start action-sop-rtsp.service
```

Inspect status and live logs:

```bash
sudo systemctl status action-sop-web.service action-sop-rtsp.service
sudo journalctl \
  -u action-sop-web.service \
  -u action-sop-rtsp.service \
  -f
```

Open `http://<JETSON_IP>:8000/` from an approved LAN workstation. Restrict port
8000 with the host/network firewall; binding to `0.0.0.0` does not provide TLS.

## Recovery and performance defaults

The RTSP worker has two recovery layers:

1. `run_sop_mvp` retries capture failures forever with bounded backoff.
2. systemd restarts the Python process after an unhandled failure or clean exit.

`active (running)` confirms the process exists, including while it retries an
unavailable RTSP source. Check the journal and new artifacts to verify useful
processing. `SOP_IMAGE_SIZE` controls model input, not camera stream resolution;
the incoming frame dimensions are set by the camera/NVR. The worker checks
each decoded frame for resolution changes, logs the old/new dimensions, and
resolves both SOP and helmet alert ROIs again from their calibration coordinates.
This also applies after reconnects. Rescaling preserves coordinates but cannot
recover small-object detail lost in a lower-resolution stream. If the source
unexpectedly drops from 1920x1080 to 640x360, verify the selected channel and
main-stream encoding settings on the camera/NVR. With older worker code,
restart the service after restoring the source resolution to discard cached ROIs.

Initial live settings are deliberately conservative:

- TensorRT, batch size 1
- 640-pixel model input
- 5 analyzed frames per second
- RTSP capture buffer hint of one frame
- FFmpeg capture preference
- 10-second open timeout and 5-second read timeout
- no full-run video recording

The web service uses one Uvicorn process and SQLite, automatically qualifies a
`roll_sop_v1` session when both `cleaned` and `labeled` are `DONE`, and rescans
the shared data directory every five seconds. Manual review remains available
to correct an AI result. Do not add multiple Uvicorn workers around the same
SQLite file without measuring and testing write behavior.

Tune `/etc/action-sop/rtsp.env` only after collecting live GPU, CPU, memory,
temperature, frame-cadence, and disk-growth evidence.

## Optional cleaning-cloth confidence

The RTSP worker normally uses `SOP_CONFIDENCE` for roll, cleaning cloth, and
label detections. The runner also supports a per-class `--label-conf` override.
To trial a lower threshold for cleaning cloth alone, set this in
`/etc/action-sop/rtsp.env`:

```ini
SOP_CLEANING_CLOTH_ARGS="--label-conf cleaning_cloth=0.25"
```

The `0.25` value is an initial comparison point, not an accepted threshold.
It leaves the roll and label thresholds at `SOP_CONFIDENCE` and does not add
another inference pass. Lower scores can increase false cleaning evidence, so
compare missed cleaning cases and false `cleaned=DONE` cases before keeping it.
An empty value restores the general threshold. Existing protected environment
files are preserved on reinstall; add the variable explicitly on a deployed
Jetson, rerun the RTSP installer with `--start`, and verify that the running
process has consecutive `--label-conf` and `cleaning_cloth=0.25` arguments.

## Optional blue-roll exclusion

Blue outer covering identifies rolls whose wrapping SOP was completed upstairs.
After validating the rule against recorded blue and non-blue rolls from this
camera, set `SOP_BLUE_ROLL_ARGS="--exclude-blue-rolls"` in
`/etc/action-sop/rtsp.env`. The default blue fraction threshold is `0.30`; add
`--blue-roll-min-fraction VALUE` only when replay evidence supports a different
value. Rerender the RTSP unit with the installer and restart the worker. The
rule is off when `SOP_BLUE_ROLL_ARGS` is empty. Its exclusion counts are stored
in the run configuration; old review records are unaffected.

## Automatic roll scope (SOP_AUTO_SCOPE)

The RTSP worker records each session's roll colour on entry and on exit
(`appearance` in `checklist.json`). With `SOP_AUTO_SCOPE="1"` in
`/etc/action-sop/web.env`, the website uses it (rule in
`Action_Detection_SOP/roll_scope.py`, recomputed from the stored colours, so
older sessions with `appearance` follow the current rule too):

| Entry → exit | Website result |
|---|---|
| white → white | Dikeluarkan dari SOP, source Otomatis (base paper, cleaned/labelled or not) |
| any entry → blue exit, or weak blue at both ends | Dikeluarkan dari SOP, Otomatis (wrapped blue before this area) |
| brown/blue → white | Perlu ditinjau, even when the machine says Sesuai |
| anything else | unchanged (auto-approve Sesuai, otherwise Perlu ditinjau) |

A reviewer's decision always wins over the automatic one. The default is off;
`--auto-scope` / `--no-auto-scope` override the environment when running the
script by hand. `/api/config` reports `auto_scope_enabled`, and `/api/stats`
counts `auto_out_of_scope`.

Rollout:
1. Deploy with the switch off and compare the shadow report with reviewers.
2. Set `SOP_AUTO_SCOPE="1"` in `/etc/action-sop/web.env` **and**
   `SOP_BLUE_ROLL_ARGS=""` in `/etc/action-sop/rtsp.env` (blue rolls are now
   excluded by the scope rule after recording, instead of being dropped by the
   blue gate), then restart `action-sop-rtsp` and `action-sop-web`.
3. Rollback: `SOP_AUTO_SCOPE="0"` and restart `action-sop-web`. No stored data
   changes in either direction.

## Hide excluded sessions (SOP_HIDE_EXCLUDED)

With `SOP_HIDE_EXCLUDED="1"` in `/etc/action-sop/web.env`, sessions whose
effective review status is `OUT_OF_SCOPE` (Dikeluarkan dari SOP, manual or
automatic) are hidden but kept: they are still recorded with their evidence
and remain reachable by direct link (`/api/sessions/{session_uid}`), but they
are left out by default of the dashboard, the review queue/cards and chart,
and `GET /api/sessions`, `GET /api/sessions/export.csv` and
`GET /api/sessions/export.xlsx`. `/api/stats` reports `hide_excluded: true`,
`excluded_sessions` (the same count as `out_of_scope`), and an
`in_scope_sessions`/`total_sessions` that no longer counts excluded rolls.
With the switch on, every `/api/stats` count leaves excluded sessions out
except `out_of_scope`, `auto_out_of_scope` and `excluded_sessions` (so the
counts add up to `total_sessions`); `out_of_scope` and `auto_out_of_scope`
stay in the response for admins and the screening. `/api/config` reports
`hide_excluded_enabled`. The default is
off (`"0"`); `--hide-excluded` / `--no-hide-excluded` override the environment
when running the script by hand.

Rollout:
1. Back up `web_mvp.sqlite3` (the database configured in `web.env`).
2. Set `SOP_HIDE_EXCLUDED="1"` in `/etc/action-sop/web.env`.
3. Restart the web service: `sudo systemctl restart action-sop-web`.

Rollback: set `SOP_HIDE_EXCLUDED="0"` and restart `action-sop-web`
(`sudo systemctl restart action-sop-web`); no data changes are made in either
direction — excluded sessions were only hidden, never deleted or rewritten.

Note that dashboard totals drop for past dates when the switch is turned on,
because excluded sessions are no longer counted in `total_sessions` for any
date window.

An admin can still list excluded sessions by adding `include_excluded=1`,
for example `/api/sessions/export.csv?include_excluded=1&operator_verdict=OUT_OF_SCOPE`
(plus `date`/`date_from`/`date_to` as needed). The `operator_verdict=OUT_OF_SCOPE`
and `review_status=OUT_OF_SCOPE` filters only return rows together with
`include_excluded=1`. On `export.xlsx`, `include_excluded` is accepted but
ignored: out-of-scope rolls are always left out of the SOP Excel workbook,
and they are not counted toward the workbook session limit either.

## Short roll-session duration exclusion

The RTSP service uses the runner's existing minimum session duration check.
Set `SOP_MIN_SESSION_ARGS="--min-session-s 30"` in
`/etc/action-sop/rtsp.env` to discard a completed roll session when its
`end_time_s - start_time_s` duration is below 30 seconds. This matches the
website's **Durasi** field; a session at exactly 30 seconds is retained. The
RTSP environment example enables this 30-second threshold by default. Set the
variable to an empty string to keep sessions of all durations. Rerender the
RTSP unit with the installer and restart the worker after changing it.

## Backup and restore acceptance

For the live deployment, record the source commit and the configured data and
database paths from `/etc/action-sop/common.env` and
`/etc/action-sop/web.env`. The repository's example `data/` paths may differ
from the installed paths. Keep the protected environment files out of shared
reports.

At an agreed maintenance window, stop the RTSP worker, uploader (if deployed),
and web service before copying the SQLite database or session artifacts. Back
up the configured data root (including sessions, reports, and uploader spool),
any database outside that root, the deployed model/engine and metadata,
ROI/config, service units, and protected environment files. Store the copy on
a separate restricted disk and record its checksum. Restart services and
verify health and new session ingestion.

Prove the restore in an isolated location before relying on the backup:
restore to test paths, verify SQLite integrity, session and alert counts,
review decisions, a sample checklist/media file, and report downloads. Do not
replace production files during this test. A production recovery requires all
writers stopped before replacement and a post-restore rescan and ingestion
check.

## Optional helmet diagnostics

Set `SOP_HELMET_DIAGNOSTICS_ARGS` in `/etc/action-sop/rtsp.env` to
`"--helmet-alert-diagnostics --helmet-diagnostics-max-mb 512"` after confirming
the available disk space and required capture duration. The cap covers all
helmet diagnostic JSONL files under `SOP_DATA_DIR`; an empty value disables
capture. Existing environment files are preserved on reinstall, so set this
value explicitly on an already configured Jetson.

After pulling the updated repository, rerun the installer for the RTSP
component with the same service user, Python, and data-directory options used
for the installed service. Add `--start` to render the unit, reload systemd,
and restart the worker. Logs are written under
`<SOP_DATA_DIR>/diagnostics/helmet/YYYY-MM-DD/`. The diagnostics analyzer can
read the copied JSONL files after capture.

On diagnostic event frames, each tracked person observation may contain an
optional `shadow` object. It records the person's recent verified-helmet count
and consecutive unverified frames against the configured alert duration.
An `alert_emitted` event lists `candidate_track_ids` when those people can be
matched to diagnostic tracks in the same frame; use those IDs to interpret
the shadow state in scenes with multiple people. The analyzer prints linked
shadow values at each emitted alert when these fields are present.
`sustained_unverified` is a counterfactual for review, not an emitted alert;
the live helmet rule, 10-second default, and alert artifacts are unchanged.
The recent window is capped at 150 analyzed frames. Missing person frames
reset the shadow streak, and temporary track IDs may change when association
is lost. Older schema-v2 captures remain readable without this object.

## Retention cleanup timer

`action-sop-retention.timer` runs `action-sop-retention.service` (a
`Type=oneshot` unit) 5 minutes after boot and then every 10 minutes
while active. `Persistent=true` catches up a run that was missed while
the machine was off. The service runs as the service user:

```text
<python> -m Scripts.cleanup_retention \
  --config <project>/configs/retention.yaml \
  --data-dir ${SOP_DATA_DIR} --apply
```

`SOP_DATA_DIR` comes from `/etc/action-sop/common.env`. Each run first
does the configured age-based pass (`retention:` in
`configs/retention.yaml`), then the storage overwrite pass: when free
space on the data filesystem is below `storage.min_free_gb` (3 GB by
default), it deletes the oldest day's video and repeats, oldest day
first, until free space is back at or above the floor.

What the storage overwrite does and does not delete:

- **Deletes:** regular `*.webm`/`*.mp4` files only (case-insensitive),
  under `sessions/YYYY-MM-DD/` and `alerts/YYYY-MM-DD/`. Both roots for
  a date are processed together; days with no video left are skipped.
- **Keeps:** every JSON record, thumbnail, folder, and any other file
  type. Records are kept forever; an old session or alert whose video
  was removed still appears with its metadata and thumbnail, just with
  no clip to play. `diagnostics/` is not touched by this pass.
- **Protected:** the newest `storage.min_keep_days` date folders
  (2 by default — today and yesterday) are never touched, so the
  active session and its evidence writer are safe.

If free space is still below the floor after every candidate day has
been processed, the script logs `CRITICAL` and exits with code 3. The
unit deliberately does not treat 3 as success, so it shows as `FAILED`
in `systemctl --failed`. It never falls back to deleting records.

Install the timer (it needs only `common.env`, which the installer
already creates; `--component all` includes it too). Pass the same
`--data-dir`, `--service-user`, and `--python-bin` used for the
original RTSP/web install. On the production Jetson the data
directory is `/var/lib/action-sop/roll_sop_v1`; without `--data-dir`
the installer defaults to `<project>/data/roll_sop_v1` and creates
and chowns that folder in the repository instead:

```bash
sudo bash Scripts/install_systemd_services.sh --component retention \
  --data-dir /var/lib/action-sop/roll_sop_v1 --start
```

`--start` enables and starts the timer, then runs one cleanup
immediately so the first pass does not wait for the timer. If that
first run exits non-zero, the installer prints a warning instead of
aborting; check the journal.

Dry run by hand (deletes nothing; prints the JSON plan on stdout and
one line per affected day on stderr). Use the data directory from
`/etc/action-sop/common.env`:

```bash
.venv/bin/python -m Scripts.cleanup_retention \
  --config configs/retention.yaml \
  --data-dir /var/lib/action-sop/roll_sop_v1
```

Logs and results:

```bash
sudo journalctl -u action-sop-retention.service -f
sudo systemctl status action-sop-retention.timer
systemctl list-timers action-sop-retention.timer
systemctl --failed
sudo systemctl start action-sop-retention.service   # manual immediate run
```

After each `--apply` run, the full summary is written to
`${SOP_DATA_DIR}/_retention/last_run.json`: free space before/after,
whether the overwrite triggered, the days processed (bytes freed and
session/alert clip counts), the protected days, and whether it ran
out of candidates (`exhausted`).

## Stop or restart

```bash
sudo systemctl restart action-sop-rtsp.service
sudo systemctl restart action-sop-web.service

sudo systemctl stop action-sop-rtsp.service action-sop-web.service
```

`systemctl stop` does not trigger the configured automatic restart.
