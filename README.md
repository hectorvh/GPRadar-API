# GPRadar-API

[![tests](https://github.com/hectorvh/GPRadar-API/actions/workflows/tests.yml/badge.svg)](https://github.com/hectorvh/GPRadar-API/actions/workflows/tests.yml)
[![License](https://img.shields.io/github/license/hectorvh/GPRadar-API)](https://github.com/hectorvh/GPRadar-API/blob/main/LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![Model on Hugging Face](https://img.shields.io/badge/model-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/hectorvh/gpradar-hyperbola-yolo)
[![Live demo](https://img.shields.io/website?url=https%3A%2F%2Fgpradar.hectorvh.com&label=live%20demo&up_message=online&down_message=offline)](https://gpradar.hectorvh.com)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24339818.svg)](https://doi.org/10.5281/zenodo.24339818)

A small web service that finds hyperbolas (buried pipes, voids, rocks) in
ground-penetrating radar (GPR) B-scans. You send it a B-scan image or a gprMax
simulation output. It runs the GPRadar processing chain and a YOLO11n detector
(ONNX, CPU only), then returns the boxes with their apex position, in traces and
samples and, when the scan's metadata allows, in metres, nanoseconds and approximate depth.
When the trace spacing and time window are known, each detection also gets a
buried circle fitted to its hyperbola (position, top depth, radius), and the
record is migrated as a check of the velocity.

It is the backend of the GPRadar demo, live at <https://gpradar.hectorvh.com>
(web interface: [hectorvh/GPRadar-UI](https://github.com/hectorvh/GPRadar-UI)).
The research code (processing, simulation, training) lives in
[hectorvh/GPRadar](https://github.com/hectorvh/GPRadar). The service is sized
for Render's free tier: 512 MB RAM and 0.1 CPU.

## Quick start

You need **Python 3.12** (the pinned numpy does not install on 3.11) and a
local copy of the model (`best.onnx`). Use a virtual environment so `pip`
and `uvicorn` come from 3.12:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
MODEL_PATH=/path/to/best.onnx .venv/bin/python -m uvicorn app.main:app --port 8000
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:MODEL_PATH = "C:\path\to\best.onnx"   # the real path to your file
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

If `best.onnx` is at `model/best.onnx`, `MODEL_PATH` is not needed.

Then open <http://localhost:8000/docs> to try `/run` in the browser, or
from another terminal:

```bash
curl http://localhost:8000/health
curl -F sample_id=<id from /samples> http://localhost:8000/run
```

To run it in Docker instead, see [Run with Docker](#run-with-docker). For
setup details and the tests, see [Run locally](#run-locally).

## Licence

**AGPL-3.0** (see [LICENSE](LICENSE)). The detector weights are AGPL-3.0
(Ultralytics YOLO11), and the processing code is vendored from GPRadar, which is
AGPL-3.0 too. If you run this service for other people over a network, the AGPL
requires you to offer them its source code: the web UI links to this repository in its About dialog (the ⓘ button in the top bar).

## Model

| | |
|---|---|
| Repository | [hectorvh/gpradar-hyperbola-yolo](https://huggingface.co/hectorvh/gpradar-hyperbola-yolo) |
| File | `best.onnx` (YOLO11n, 224 x 224 input, output `(1, 5, 1029)`, no NMS in the graph) |
| Revision | pinned with the Docker build argument `HF_REVISION` (a full commit hash; `/health` reports it) |
| SHA-256 | `965ab4f73869c234a75a9ce1a0437ac243b0b2520aa77e5f6b364a354112b42d` (the file `tests/fixtures/golden.json` was made with) |

The Docker build downloads the model once at that revision and stores it in the
image, so the running service never contacts Hugging Face. `GET /health` reports
the repository, revision and SHA-256 of the model it loaded.

## Data

- Real B-scan images: Mojahid et al. (2025), *Intelligent recognition of subsurface
  utilities and voids using ground-penetrating radar and deep learning techniques:
  Data of GPR profiles images*, Mendeley Data, DOI
  [10.17632/ww7fd9t325.1](https://doi.org/10.17632/ww7fd9t325.1). Licence CC BY 4.0.
  The seven Mendeley images in `app/samples/` are all from its train split.
- Simulated scenes: made with gprMax (Warren, Giannopoulos and Giannakis 2016,
  *gprMax: Open source software to simulate electromagnetic wave propagation for
  Ground Penetrating Radar*, Computer Physics Communications 209, 163-170).
- Field record (catalog sample `usgs_dinner_point_0000_0299`): Fiore, A.R.
  (2018), *Raw ground-penetrating radar data, Edwin B. Forsythe National
  Wildlife Refuge, New Jersey, 2014-15*, U.S. Geological Survey data release,
  [10.5066/F7JH3KBD](https://doi.org/10.5066/F7JH3KBD). Public domain.
- Every sample's `source` in `GET /samples` names the GPRadar file and version
  it was copied from, and its `licence`.

## API

| Method | Path | |
|---|---|---|
| GET | `/health` | `{status, api_version, model: {repo, file, revision, sha256}}` |
| GET | `/samples` | the featured demo samples: `[{id, name, kind, default_mode, citation, description, metadata, featured, licence, source, has_stored_result}]`; `?include=catalog` lists every sample (2.1.0) |
| GET | `/samples/{id}/result` | (2.1.0) the sample's stored `/run` response for its default setup, with `stored: true`; 404 `not_found` for an unknown id, 409 `not_ready` if there is no stored result |
| POST | `/run` | multipart form: `file` **or** `sample_id`, `mode` (`full` / `detector`), `metadata` (JSON string), and (2.0.0) `steps`, `gain_method`, `sec_attenuation_db_m`, `sec_max_gain_db`, `sec_power`, `migrate` |

`file` can be PNG, JPEG or a gprMax HDF5 output (`.out` / `.h5`). The server checks
the file type from its first bytes and ignores the file name.

**Metadata.** `metadata` fields, all optional: `frequency_mhz` (10-3000),
`time_window_ns` (1-5000), `trace_spacing_m` (0.001-5), `velocity_m_ns`
(0.01-0.3), `eps_r` (1-81), `tx_rx_offset_m` (0-2); out of range gives 422.
Each field resolves user → file → sample → default and the response says which
(`source`: `user`, `file`, `sample` or `default`). `file` is what the uploaded
or bundled file records (gprMax: time window, trace spacing, frequency and the
Tx-Rx offset from the antenna positions). `sample` is the bundled sample's
`metadata` from `GET /samples`, which only fills gaps the file leaves and may
be assumed (its `note` says so; an "assumed" note is also a warning).
Defaults: 400 MHz, 0.10 m/ns, offset 0; the time window and trace spacing have
no default, so the axes of a plain image stay in traces and samples.
`eps_r` and `velocity_m_ns` are one value seen two ways (v = c / sqrt(eps_r)):
send either, and both come back with the same `source`. Sending both is a 422
if they differ by more than 1 %. When a value you send replaces the file's or
the sample's, a warning says so.

**Processing choices** (`full` mode only). `steps` is a JSON array of step
names from `time_zero`, `dewow`, `background`, `bandpass`, `gain`; missing means
all of them. They always run in that order, whatever the order sent. Images
never run `time_zero`. `gain_method` is `sec` or `agc`. Since 2.2.0 the
default on raw records (gprMax files and the `.npz` samples) is `sec`; images
in `full` mode keep `agc` as their default. SEC uses the resolved velocity and
`sec_attenuation_db_m` (0-100, default 2), `sec_max_gain_db` (0-120, default
60) and `sec_power` (0-2, default 1). With every step, `gain_method=agc` gives
the 1.1 chain bit for bit; send it if you need the 1.1 output. The detector
was trained on AGC-style images, and SEC was compared with AGC on few scenes
(`results/gain_comparison.csv` in GPRadar). Settings that do not apply (gain fields without `gain` in `steps`,
SEC fields with AGC, steps in `detector` mode) are ignored with a warning. An
unknown step, a `steps` value that is not a JSON array, or a value out of range
is a 400 `bad_request`.

**Migration.** `migrate` (`true` / `false`; default true when the trace spacing
and time window are known) runs Stolt migration after detection, on the
full-resolution record: the same steps up to band-pass, migration at the
resolved velocity, then the same gain. It gives `images.migrated_png` (same
8-bit scaling and size rule as `processed_png`, so the same `box_norm` boxes
fit it) and `circle.migrated_focus` (where each box's energy collapsed to,
`x_m` and `depth_m`). It assumes one constant velocity and zero Tx-Rx offset
(a warning says so) and never changes the detections. It is skipped with a
warning when trace spacing or time window is unknown, on images in `detector`
mode, and for a record over `MIGRATE_MAX_ELEMENTS` (default 500,000 samples x
traces), with "migration skipped: record too large for migration (N values,
limit 500000)"; then `migrated_png` is null and detections and circles are
unchanged. Focus depths are measured from the same transmission time as the
circle, so `migrated_focus.depth_m` and `circle.top_depth_m` compare directly
(on the gprMax sample 0.989 m against 0.978 m).

**Response.** It contains every detection with confidence ≥ 0.05, so the UI can filter
by threshold without another request. The `processed_png` image is exactly what
the model saw, and `box_px` is in its pixels. The apex is the top centre of a box:
`twt_ns = y_min / height x time_window_ns`, `distance_m = x_centre_trace x trace_spacing_m`,
`depth_m = velocity x twt_ns / 2` (approximate). The apex is not the target: a
box cut by the image edge is not centred on its hyperbola (`distance_m` 2.99 m
against `circle.x_m` 2.53 m on the gprMax sample), so place targets with
`circle.x_m` and `circle.top_depth_m` when there is a circle.

`processing` says what ran: `steps_available`, `steps_run`, `steps_skipped`
(each `{name, reason}`: `not requested`, `no time zero for images` or `detector
mode`) and `parameters` (`dewow_ns`, `band_low_hz`, `band_high_hz`,
`gain_method`, `agc_ns`, `sec_attenuation_db_m`, `sec_max_gain_db`,
`sec_power`; null for steps that did not run). `timings_ms` has `read`,
`preprocess`, `inference`, `fit`, `migrate` and `total`.

**Circles.** Each detection's `circle` is the buried circle that best explains
its hyperbola (GPRadar `src/09a_hyperbola_fit.py`): picks along the hyperbola
in the full-resolution record (never the 224 x 224 model image), then a robust
least-squares fit at the resolved velocity, with the Tx-Rx offset. It is null
when the trace spacing or time window is unknown (one warning), and for
detections beyond the 30 most confident. `x_m` is measured from the first
trace; depths are below the surface, from the moment of transmission.

| Field | |
|---|---|
| `x_m`, `top_depth_m`, `centre_depth_m`, `radius_m` | the circle, in metres; `x_m` and `top_depth_m` are the reliable ones |
| `x_std_m`, `centre_depth_std_m`, `radius_std_m` | 1-sigma from the pick scatter (not model error) |
| `rms_ns`, `n_picks` | fit residual and number of picks |
| `velocity_m_ns` | the velocity used (from `eps_r` / `velocity_m_ns`) |
| `fitted_velocity_m_ns` | the velocity a free fit of the same hyperbola prefers: a check on the one used |
| `status` | `ok`, `poor_fit`, `radius_unresolved` or `too_few_picks` |
| `reason` | which rule set the status, in a few words; null for `ok` |
| `migrated_focus` | `{x_m, depth_m}` after migration, or null |

`status`: `poor_fit` when the RMS is above a quarter of the centre period or
the top sits on the surface bound; `radius_unresolved` when the radius
uncertainty is larger than the radius, the radius is wider than half the box,
or the centre is below the record (position and top may still be fine);
`too_few_picks` below 5 picks (values null). Limits: one constant velocity;
the radius is the least reliable value (on the gprMax sample 0.30 m fitted
against 0.21 m true, while position and top are within 1 mm); images have no
time-zero reference, so the top of the image counts as transmission and image
depths may be offset (a warning says so); in `detector` mode on a gprMax file
the circles use the unprocessed record (a warning says so).

A detection with a circle, from the gprMax sample (`sample_id` only):

```json
{
  "id": 1,
  "confidence": 0.6179,
  "box_px": {"x_min": 42.06, "y_min": 79.45, "x_max": 223.31, "y_max": 224.0},
  "box_norm": {"x_min": 0.18775, "y_min": 0.35468, "x_max": 0.99691, "y_max": 1.0},
  "apex": {"trace": 59.825, "sample": 1133.8997, "distance_m": 2.9913, "twt_ns": 16.7155, "depth_m": 0.9215},
  "circle": {
    "x_m": 2.5256, "top_depth_m": 0.9775, "centre_depth_m": 1.2731, "radius_m": 0.2957,
    "x_std_m": 0.0015, "centre_depth_std_m": 0.0055, "radius_std_m": 0.0045,
    "rms_ns": 0.1286, "n_picks": 80,
    "velocity_m_ns": 0.1103, "fitted_velocity_m_ns": 0.1103,
    "status": "ok", "reason": null,
    "migrated_focus": {"x_m": 2.5, "depth_m": 0.989}
  }
}
```

The true target there is at `x_m` 2.5249, top 0.9784 m, radius 0.2142 m.

**Samples and stored results** (2.1.0). Plain `GET /samples` returns the
featured samples, the same three as in 2.0 (with the new fields `featured`,
`licence`, `source` and `has_stored_result`). `GET /samples?include=catalog`
adds the catalog samples (`featured: false`). Every id works with
`POST /run` and `GET /samples/{id}/result`, listed or not. `kind` is `image`
(a B-scan picture), `gprmax` (a gprMax simulation) or `field` (a real raw
radar record); `/run` reports both record kinds as `input.kind` `"gprmax"`.
Each sample's default `/run` (only `sample_id`, or the defaults sent
explicitly: its default mode, no metadata, every step, the default gain
(SEC on raw records; send no `gain_method` or `sec`), no SEC field, no `migrate`) is
stored in `app/samples/results/<id>.json`. `/run` with that setup returns the
stored response at once, with this run's `run_id` and `stored: true`; its
`timings_ms` are those of the stored run. Any other setup is computed, and
`stored` is absent (false). A stored result is used only if it was made by
this API version with the loaded model (repo and revision); otherwise
`has_stored_result` is false, `/result` gives 409 and `/run` computes. The
Docker build stores every result with the image's own model. To store or
check them by hand (set `MODEL_PATH` and `MODEL_REVISION` as the server has
them):

```bash
python scripts/store_sample_results.py --all           # or --id <id>
python scripts/store_sample_results.py --all --check   # exit 1 if a stored file differs
```

`--check` compares boxes and scores to 1e-4 and everything else exactly
(not `run_id` or the timing values). `scripts/add_sample.py` adds a sample
from the GPRadar repository: it refuses existing ids, files over the upload
limits and any Mendeley image of the locked test split, copies the file,
appends the manifest entry and stores its result (`--help` for the fields).

**Errors** are `{"error": {"code", "message"}}` with these codes: 400 `bad_request`, 404 `not_found`,
409 `not_ready`, 413 `too_large`, 415 `unsupported_type`, 422 `invalid_metadata`, 429 `rate_limited`,
503 `busy`, 504 `timeout`. The interactive schema is at `/docs`.

**Compatibility with 1.1.** Every 1.1 field is still in the response with the
same name, type and meaning; `tests/test_golden.py` checks the values against
API 1.1.1. Images and `detector` mode give the 1.1 values. Raw records in
`full` mode run SEC by default since 2.2.0, so their processed image,
detections and circles differ from 1.1; with `gain_method=agc` they give the
1.1 values (that is what the golden test compares). On the bundled samples, the
sample metadata changes some: the Mendeley images get a 50 ns time axis and a
depth axis, and the gprMax sample's depths use eps_r 7.393.

**Modes.**
- gprMax, `full` (default): time zero, dewow, mean-trace removal, band-pass,
  gain (SEC by default, AGC with `gain_method=agc`; windows of three periods
  of the centre frequency) on the whole record,
  robust 8-bit scaling, then the resize rule below. The raw record is returned
  too (`raw_png`, same resize). `steps` and `gain_method` change the chain.
- gprMax, `detector`: robust 8-bit scaling, the same resize, and a warning.
- image, `detector` (default): 8-bit grey (EXIF orientation applied; colour
  images are converted with a warning) straight to the model. JPEGs that the
  model would shrink anyway are decoded at reduced size with `Image.draft("L")`
  (1/2 to 1/8, keeping at least 448 px on the side the model scales to 224; a
  warning says so). Smaller JPEGs decode exactly as in GPRadar 06f.
- image, `full`: allowed with a warning. Pixels become `(v - 128) / 128`,
  `dt = time_window_ns / height` (default 50 ns), then dewow, background
  removal, band-pass and AGC (no time zero), or the steps and gain chosen.

**Resize rule for raw records (gprMax uploads and the bundled `.npz`).** The
8-bit record image is resized to exactly **224 x 224** with Pillow bilinear
(`Image.fromarray(u8, "L").resize((224, 224), Image.Resampling.BILINEAR)`),
whatever the number of traces and samples, in this order: process the whole
record → `robust_to_uint8` → resize. This is GPRadar
`src/07a_export_demo_samples.py` `processed_image`, which made the golden
input; `tests/test_pipeline.py` checks that the bundled scene reproduces the
stored `processed_u8_224` exactly. So a long record is squeezed rather than tiled, as
the training crops were (05a also resized every crop to 224 x 224). `box_px`
is in that 224 x 224 image; apex `trace`/`sample` are mapped back to the record.

**Tiling (images only).** If width / height ≤ 2 the whole image goes to the model. Longer
profiles are cut into square windows (side = height) with 50% overlap; boxes cut
by a window edge are joined with the matching box from the next window, then NMS
(IoU 0.5). At most 12 windows (`MAX_WINDOWS`); a longer profile is cut and the
response says so. Returned images wider than 2000 px are downscaled for display
only: `box_px` stays in model-image pixels, and `box_norm` (0-1) is for drawing.

**Limits** (environment variables, plan 2.3):

| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `http://localhost:5173` | CORS allow-list, comma-separated (no `*`); in production e.g. `https://gpradar.hectorvh.com,https://<site>.netlify.app` |
| `MAX_IMAGE_MB` | 10 | image upload limit |
| `MAX_RAW_MB` | 25 | gprMax upload limit |
| `MAX_TRACES` / `MAX_SAMPLES` | 4000 / 4096 | array size guard |
| `MAX_ARRAY_ELEMENTS` | 2,000,000 | samples x traces through the float chain (memory guard, see below) |
| `MIGRATE_MAX_ELEMENTS` | 500,000 | samples x traces for migration; larger records are not migrated (warning) |
| `MAX_PIXELS` | 12,000,000 | image pixel limit (Pillow `MAX_IMAGE_PIXELS` and our own check) |
| `RUN_TIMEOUT_S` | 25 | hard limit per run (504) |
| `MAX_CONCURRENT_RUNS` | 1 | semaphore; extra requests wait `QUEUE_WAIT_S` (2), then 503 |
| `RATE_LIMIT_PER_MIN` | 10 | `/run` per client IP |
| `CLIENT_IP_HEADER` | `cf-connecting-ip` | header that holds the one real client IP (set by Cloudflare); empty turns it off |
| `TRUSTED_PROXY_HOPS` | 1 | fallback when that header is missing: the client IP is the `X-Forwarded-For` entry this many places from the right |
| `LOG_CLIENT_IP_SOURCES` | off | `1` logs the client IP check on every `/run`, not just the first (for testing a deploy) |
| `MIN_CONF` | 0.05 | lowest confidence returned |
| `MAX_WINDOWS` | 12 | tiling cap |
| `ONNX_THREADS` | 1 | onnxruntime intra/inter-op threads |
| `LOG_LEVEL` | info | log level |

Size limits are enforced while the upload streams: `Content-Length` is checked
first, and then the bytes are counted, so a missing or false header cannot get
past the limit. The file type comes from magic bytes, not the extension.
`MAX_ARRAY_ELEMENTS` exists because the float64 chain makes several copies of
the record: a 4096 x 4000 record would not fit in 512 MB (measured: 2M values
peak at ~290 MB, 4M values ~450 MB). The logs record run_id, kind, mode, size class,
timings and status code. They never record file names or file contents.
`/docs` is on deliberately (portfolio project).

**Client IP.** On Render a request goes from the client to Cloudflare, then to
Render's proxy, then to the app. Render's proxy only adds to `X-Forwarded-For`,
so the right-most entry there is a Cloudflare server, and everything to its
left can be made up by the client. Cloudflare sets `CF-Connecting-IP` to the
real client address, so the rate limit uses that header when it holds exactly
one valid IP, and only falls back to `X-Forwarded-For` (`TRUSTED_PROXY_HOPS`)
and then the socket peer when it does not. uvicorn runs with
`--no-proxy-headers`, so the app is the only place that reads these headers.

**Checking it on Render.** The first `/run` after each start logs one INFO
line: which source was used, how many `X-Forwarded-For` entries there were,
whether `CF-Connecting-IP` and `True-Client-IP` were present, and the kind of
each candidate address (for example `public-ipv4`), never the address itself.
To test a deploy, set `LOG_CLIENT_IP_SOURCES=1`, then send 15 `/run` requests
in a row, each with a different made-up `X-Forwarded-For`:

```bash
for i in $(seq 1 15); do
  curl -s -o /dev/null -w "%{http_code}\n" -H "X-Forwarded-For: 10.0.0.$i" \
    -F sample_id=mendeley_utility_0028 https://<your-service>.onrender.com/run
done
```

The first 10 should return 200 and the rest 429, and the logs should show
`source=header:cf-connecting-ip`. Then remove `LOG_CLIENT_IP_SOURCES` again.

Measured peak memory (one process, including the test client's copy of the
upload): largest allowed JPEG (12 MP colour) 185 MiB; 12 MP PNG (no draft)
283 MiB; gprMax record at the 2M-value cap ~290 MiB. Migration pads the record
to twice its size (a power of two) in complex numbers, so it has its own,
lower limit, `MIGRATE_MAX_ELEMENTS` (500,000): at that limit it adds about
150 MB at its peak (measured); at the 2M-value cap it would add about 585 MB,
which does not fit in 512 MB.

## Run locally

Python 3.12:

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# the model: point MODEL_PATH at a local best.onnx (or put it in model/best.onnx)
export MODEL_PATH=/path/to/best.onnx

ALLOWED_ORIGINS=http://localhost:5173 uvicorn app.main:app --port 8000
python scripts/smoke.py http://localhost:8000     # /health and /run on each sample
```

Tests:

```bash
python -m pytest
```

If `model/best.onnx` (or the file at `MODEL_PATH`) is missing, the API tests use a
tiny dummy ONNX model and the golden tests are skipped. The golden test checks
that the API reproduces the research code's boxes (`tests/fixtures/golden.json`):
the same number of boxes at confidence ≥ 0.25, each with IoU ≥ 0.9. Two more
golden tests check the circles on the three samples (`golden_circles.json`,
1 mm) and that a 1.1-style request still gives the API 1.1.1 values
(`golden_v1_1.json`). GitHub
Actions runs `pytest` on every push. To run the golden test in CI too, set the
repository variable `HF_REVISION`; CI then downloads the model at that commit.

## Run with Docker

```bash
docker build --build-arg HF_REVISION=<HF_COMMIT> -t gpradar-api .
docker run --rm -p 8000:8000 -m 512m --cpus 0.1   -e ALLOWED_ORIGINS=http://localhost:5173 gpradar-api
python scripts/smoke.py http://localhost:8000
docker stats --no-stream
```

The build downloads `best.onnx` with `huggingface_hub` at `HF_REVISION`. It
stops with an error if the argument is missing or still the placeholder.
Optional: `--build-arg MODEL_SHA256=<hex>` checks the file's hash. It then runs
`scripts/store_sample_results.py --all`, so the image's stored sample results
are made with its own model and code.
On Render, `render.yaml` is a Blueprint that defines the service. It deploys
to the Frankfurt region (EU Central) on the free plan. Its values override the defaults
in the limits table, so `tests/test_render_config.py` fails if any limit there
is larger than its default in `app/config.py`.
Render passes environment variables to the Docker build as build arguments,
so you set `HF_REVISION` and `ALLOWED_ORIGINS` in the Render dashboard.

## Layout

```
app/
  main.py        routes, CORS, error handlers, request limits
  config.py      settings from environment variables
  model.py       ONNX session (loaded once), model info + SHA-256
  detect.py      letterbox, NMS, detect (vendored from GPRadar 06f) + tiling
  readers.py     file type by magic bytes; image -> uint8; gprMax / sample .npz -> GprScan
  pipeline.py    input -> model image; processing choices; the /run job
  fit.py         circles from detection boxes (vendored from GPRadar 09a)
  migration.py   Stolt migration and focus points (vendored from GPRadar 09c)
  axes.py        metadata (user / file / sample / default) and physical axes, apex
  schemas.py     Pydantic models of the responses
  ratelimit.py   per-IP token bucket
  gpr/           vendored from GPRadar (each file names its source and commit)
  samples/       manifest.json + demo files; results/<id>.json (stored default /run of each)
tests/           pytest; fixtures/ (golden.json, golden_circles.json, golden_v1_1.json, circle_fixture.json)
scripts/         smoke.py (calls /health and /run on each sample); store_sample_results.py; add_sample.py
```

The vendored code is copied from GPRadar, and each file (or marked block) says
which source file and commit it came from: `app/gpr/chain.py`, `loader.py`
and `mala.py` at `1b052df`; `app/fit.py` (the circle fit) at GPRadar v2.0.0
(`aa0fe4c`), and `app/gpr/preprocessing.py` and `app/migration.py` at the
same commit. To update it, change GPRadar first and copy the code again. Do
not edit the copies here.
