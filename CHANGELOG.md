# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 2.2.0 (YYYY-MM-DD)

The default gain on raw records is now SEC. Every 2.1 field is unchanged;
the values on raw records in `full` mode change by design.

### Changed

- Default `gain_method` is `sec` (was `agc`) for raw records (gprMax files
  and the `.npz` samples) in `full` mode, with the SEC defaults as before:
  `sec_attenuation_db_m` 2, `sec_max_gain_db` 60, `sec_power` 1.
  `gain_method=agc` is still available and gives the 1.1 chain bit for bit;
  clients that need the old output send it. Images in `full` mode keep AGC
  as their default, and `detector` mode runs no gain, so both are unchanged.
- The SEC warning ("The detector was trained on AGC-style images; SEC was
  validated on few scenes.") is no longer in responses. The other gain
  warnings stay (SEC fields with AGC, gain fields without the `gain` step,
  gain settings in `detector` mode).
- Stored sample results regenerated with SEC: on the gprMax sample, 3
  detections (top confidence 0.79) instead of 5 (0.62); on the USGS record,
  none instead of 31 low-confidence ones. The default setup of a stored
  result is now SEC (no `gain_method`, or `sec`).
- `/health` reports `api_version` 2.2.0.

## 2.1.0 (2026-12-03)

Bundled samples get stored results and a catalog. A 2.0 client sees the same
`GET /samples` list and the same `/run` responses, plus new optional fields.

### Added

- Stored sample results: `app/samples/results/<id>.json` holds each
  sample's default `/run` response (`scripts/store_sample_results.py`; the
  Docker build makes them with the image's own model). They are used only if
  they were made by this API version with the loaded model (repo and
  revision).
- `GET /samples/{id}/result`: the stored response, at once and without a
  queue slot. 404 `not_found` for an unknown id, 409 `not_ready` (new error
  code) when there is no stored result.
- `RunResponse.stored` (default false): `/run` with a sample's default setup
  (its default mode, no metadata, every step, AGC, no `migrate`) returns the
  stored response with `stored: true` and this run's `run_id`. Any other
  setup is computed as before.
- Catalog samples, listed only by `GET /samples?include=catalog`: Mendeley
  `mendeley_utility_0031`, `mendeley_utility_0156`, `mendeley_void_0068`,
  `mendeley_intact_0002` and `mendeley_intact_0005` (train split; the intact
  ones have no target), the gprMax `gprmax_pipe_1500mhz` (1 cm pipe at
  1.5 GHz; the detector finds nothing there) and the USGS field record
  `usgs_dinner_point_0000_0299` (Fiore 2018, public domain).
- Sample fields `featured`, `licence`, `source` (the GPRadar file and
  version it came from) and `has_stored_result`.
- Sample kind "field" (real raw radar record).
- `scripts/add_sample.py`: adds a sample from the GPRadar repository and
  stores its result. It refuses existing ids, files over the upload limits
  and any Mendeley image of the locked test split.

### Changed

- None of the 2.0 fields. Plain `GET /samples` still lists exactly the three
  2.0 samples (now `featured: true`).
- `/health` reports `api_version` 2.1.0.

## 2.0.0 (2026-12-03)

The major version marks the new analysis contract: circles, processing
choices and migration. Every 1.1 field is still in the response, with the
same name, type and meaning, so 1.1 clients keep working.

### Added

- Metadata `eps_r` (1-81) and `tx_rx_offset_m` (0-2 m, default 0). `eps_r`
  and `velocity_m_ns` are one value seen two ways (v = c / sqrt(eps_r)): send
  either; sending both is a 422 `invalid_metadata` if they differ by more
  than 1 %. The offset is read from gprMax files (antenna positions).
- `circle` on every detection: a buried circle fitted to the hyperbola
  (`x_m`, `top_depth_m`, `centre_depth_m`, `radius_m`, their 1-sigma values
  `x_std_m`, `centre_depth_std_m`, `radius_std_m`, `rms_ns`, `n_picks`,
  `velocity_m_ns`, `fitted_velocity_m_ns`, `status` and `reason`). Null when
  trace spacing or time window is unknown, or beyond the 30 most confident
  detections.
- Sample metadata: `GET /samples` returns `metadata` per sample (values and a
  `note`). A sample run uses those values where the file has none, with the
  new metadata `source` value `"sample"` (precedence user > file > sample >
  default). A note that says the values are assumed is also a warning.
- `timings_ms.fit` and `timings_ms.migrate`.
- Request field `steps` (a JSON array of `time_zero`, `dewow`, `background`,
  `bandpass`, `gain`; always run in that order), and the gain fields
  `gain_method` (`agc` or `sec`), `sec_attenuation_db_m`, `sec_max_gain_db`
  and `sec_power`. Without them the chain is the 1.1 chain, bit for bit.
- Response object `processing`: `steps_available`, `steps_run`,
  `steps_skipped` (with a `reason` each) and `parameters`.
- Migration after detection (Stolt, constant velocity): request field
  `migrate` (default on when trace spacing and time window are known),
  `images.migrated_png` and `circle.migrated_focus` (`x_m`, `depth_m`, with
  the depth measured from the same transmission time as the circle).
  Migration never changes the detections.
- Setting `MIGRATE_MAX_ELEMENTS` (default 500,000 samples x traces). A larger
  record is not migrated: warning "migration skipped: record too large for
  migration (N values, limit 500000)", `migrated_png` null, detections and
  circles unchanged.

### Changed

- None of the 1.1 fields: nothing was removed, renamed or retyped.
- For the bundled samples some 1.1 values differ, because their sample
  metadata now fills gaps: the two Mendeley images get a 50 ns time axis and
  a depth axis, and the gprMax sample's depths use eps_r 7.393 (0.110 m/ns)
  instead of the 0.10 m/ns default. Uploaded files give the 1.1 values.
- `metadata.*.source` can now also be `"sample"`.
- `/health` reports `api_version` 2.0.0.

### Vendored code

- The circle fit (`app/fit.py`) is GPRadar `src/09a_hyperbola_fit.py`, the
  migration (`app/migration.py`) is `src/09c_migration.py` and the chain
  steps (`app/gpr/preprocessing.py`) are `src/02b_preprocessing.py`, copied
  unchanged (the first two in marked blocks) from GPRadar v2.0.0 (`aa0fe4c`).

## 1.1.1 (2026-11-19)

### Changed

- Sample display names in `app/samples/manifest.json`: "Utility (Mendeley)",
  "Void (Mendeley)" and "400 MHz (gprMax)". Sample ids are unchanged.
- README: link to the live demo, a production example for `ALLOWED_ORIGINS`
  (CORS), and a note that the web UI's About dialog links to this repository.

## 1.1.0

- First public version.
