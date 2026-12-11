# MGB Datasets Rebuild Design Spec


## Pipeline overview

All proposed scripts will live under `src/datasets/private/`. Outputs are all
relative to `/storage/data/tinyaf/2026-12-10/mgb/`. `<hospital>` means
separate BWH and MGH artifacts under `bwh/` and `mgh/`, respectively.
Rebuild from the full ECG archives and leave legacy data unchanged.

| Stage | Proposed script | Output table |
|---|---|---|
| 1. Scrape ECG metadata | `scrape_ecg_metadata.py` | `<hospital>/01_scraped_ecg_metadata.parquet` |
| 2. Load patient metadata | `load_patient_metadata.py` | Shared `02_patient_metadata.parquet` |
| 3. Resolve identity/demographics | `resolve_identity_and_demographics.py` | `<hospital>/03_ecg_identity_and_demographics.parquet` |
| 4. Extract rhythm labels | `extract_labels.py` | `<hospital>/04_ecg_labels.parquet` |
| 5. Process waveforms and features | `process_waveforms.py` | `<hospital>/05_ecg_features_and_qc.parquet`; temporary processed-array cache |
| 6. Determine eligibility, hospital overlap, and save eligible arrays | `determine_eligibility.py` | `<hospital>/06_ecg_eligibility.parquet`, plus eligible-only shards in `<hospital>/waveforms/` |
| 7. Assign splits and assemble final cohorts | `assign_splits.py` | `<hospital>/07_final_cohort.parquet` |
| 8. Report manuscript cohort statistics | `report_cohort_statistics.py` | `<hospital>/08_cohort_statistics.csv`, also printed |

## Shared conventions

- Every ECG-level table contains `ecg_key`, the primary key for joins. Encode
  `[hospital, relative_path, ecg_group]` as compact JSON using
  `json.dumps([hospital, relative_path, ecg_group], ensure_ascii=False, separators=(",", ":"))`.
- MRNs and EMPIs are normalized strings; DOB is a date. ECG timestamps retain
  local wall-clock time in `America/New_York`; UTC conversion is not required.
  Unknown or unavailable values are null.
- Labels and QC flags are nullable Booleans; null does not mean false. Status
  fields distinguish missing, invalid, conflicting, skipped, and failed results.
  Reason fields are lists of codes.

### Date/time parsing

Trim surrounding whitespace and parse only the explicit format for each source:

| Field | Accepted format | Parser format |
|---|---|---|
| ECG DOB | `MM-DD-YYYY` | `%m-%d-%Y` |
| EDW DOB | `YYYY-MM-DD` | `%Y-%m-%d` |
| MGH RPDR DOB | `MM/DD/YYYY` | `%m/%d/%Y` |
| ECG group timestamp | `YYYY-MM-DDTHH:MM:SS` | `%Y-%m-%dT%H:%M:%S` |

Validate calendar dates and times; do not guess formats or day/month order.
Missing values become null with a missing status; malformed or invalid values
become null with a parsing-failure status. Use the fallback/exclusion rules
outlined in stage 3.

### Recorded-sex mapping

The normalized analysis field has only `male`, `female`, and null values.
Trim surrounding whitespace and match source values case-insensitively:

| Source value | Normalized value / status |
|---|---|
| `Male`, `M`, `Male-M` | `male`, recognized |
| `Female`, `F`, `Female-F` | `female`, recognized |
| `Unknown`, `Unknown-U`, `U` | null, unknown |
| `X`, `X (Non-Binary)`, `Nonbinary`, `Non-binary` | null, unknown for this analysis |
| Blank or absent | null, missing |
| Any other value | null, unrecognized |

Preserve the original value in the raw field. Null values, including those
mapped from nonbinary values, follow the existing fallback rules outlined
in stage 3; exclude for unavailable sex only if no usable value remains after
allowed filling. This mapping does not itself impose a patient-wide exclusion.

## 1. Scraped ECG metadata

- **Script:** `src/datasets/private/scrape_ecg_metadata.py`.
- **Inputs:** `/storage2/shared/ecg/bwh` and `/storage2/shared/ecg/mgh`.
- **Outputs:** `bwh/01_scraped_ecg_metadata.parquet` and
  `mgh/01_scraped_ecg_metadata.parquet`.
- **Row:** one row per ECG recording, uniquely identified by `ecg_key`.

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Deterministic string derived from `hospital`, `relative_path`, `ecg_group`, using the shared encoding rule. |
| `hospital` | Configured source hospital: `bwh` or `mgh`. |
| `relative_path` | HD5 file path relative to the configured hospital archive, using forward slashes (`/`). |
| `ecg_group` | Exact full path of the discovered ECG group inside the HD5 file, `/ecg/<timestamp>`. |
| `filename_stem_raw` | HD5 filename without its extension. |
| `patientid_raw`, `patientid_clean_raw` | HD5 `patientid`, `patientid_clean`, respectively; decode strings without losing the original identifier formatting. |
| `mrn_from_filename` | Read the filename stem as a decimal integer; subtract exactly `100000000` for BWH, then store its decimal digits as a string. |
| `mrn_from_patientid`, `mrn_from_patientid_clean` | Independently trim surrounding whitespace and remove leading zeros from each valid decimal identifier; store strings. Preserve the originals in the raw columns. |
| `mrn` | Compare the MRN obtained from the filename with those from HD5 `patientid` and `patientid_clean`. Store the agreed value only when all three parse and agree; leave unresolved or conflicting cases null. |
| `mrn_status` | Use `conflict` when parsed MRN values disagree; otherwise `unresolved` if any identifier is missing or malformed, and `matched` when all three parse and agree. |
| `ecg_datetime_raw`, `ecg_datetime_local`, `ecg_datetime_status` | Preserve the group timestamp, parse as local time, and record parsing problems. |
| `dob_ecg_raw`, `dob_ecg`, `dob_ecg_status` | HD5 `dateofbirth`, its parsed date, and parse status. |
| `sex_ecg_raw` | Original HD5 `gender` value, preserved after decoding. |
| `sex_ecg` | Apply the shared recorded-sex mapping: `male`, `female`, or null. |
| `sex_ecg_status` | Record whether the value was recognized as male/female, missing, mapped to unknown, or unrecognized. |
| `diagnosis_md`, `diagnosis_pc` | Corresponding HD5 interpretation text, unchanged apart from decoding; null if absent. |
| `available_leads` | List of recognized ECG lead datasets present in the group. |
| `lead_i_samples` | Actual sample count from the shape of HD5 `I`; null if unavailable. Use this instead of retaining the separate `voltagelength` header. |
| `voltageunits_raw` | HD5 `voltageunits`, e.g. `MICROVOLTS`; used in stage 5 to verify conversion to mV before amplitude checks and processing. |
| `waveform_samplebase_raw`, `waveform_sampleexponent_raw` | HD5 `waveform_samplebase` and `waveform_sampleexponent`; preserve their values for sampling-rate validation in stage 5. |
| `metadata_read_status`, `metadata_read_errors` | Result of reading the group; keep partially readable rows and report failed fields. |

**Notes**

HD5 field names above are relative to the ECG group.

MRN candidates must contain only decimal digits after trimming surrounding
whitespace. Normalize by removing leading zeros; do not remove other characters
or coerce floating-point or scientific-notation values into identifiers. Do not
default to the filename or borrow an MRN from another ECG when a candidate is
missing or malformed.

Files that cannot be opened or enumerated go into `errors.jsonl`; their ECG
count remains unknown. Record file discovery/read counts in `summary.json`.


## 2. Load patient metadata from EDW and MGH RPDR

- **Script:** `src/datasets/private/load_patient_metadata.py`.
- **Inputs:** stage-1 MRNs plus the local files below.
- **Output:** shared `02_patient_metadata.parquet`.
- **Purpose:** collect and standardize the EDW and MGH RPDR records for the
  inventoried ECG MRNs, so stage 3 can look up the available identity and
  demographic information by `(hospital, mrn)` and apply the agreed source
  priorities.
- **Row:** one hospital MRN reported by one source (`edw` or `mgh_rpdr`),
  together with its associated EMPI and the DOB/sex reported by that same
  source. Unavailable values remain null. Different EMPI or demographic values
  reported for the same MRN are kept in separate rows.

| Input file(s) | Fields read and join |
|---|---|
| `/storage/data/rpdr/crosswalk-2023/EDW_MRN_map_20230518.csv` | `hospital`, `MRN`, `EMPI`, `PatientID`; match to ECGs with `(hospital, mrn)`. |
| `/storage/data/rpdr/crosswalk-2023/MGB_demographics_20230518.csv` | `PatientID`, `DOB`, `sex`; join to the EDW map through `PatientID`. |
| `/storage/data/rpdr/mgh/raw/**/*_Mrn.txt` | `MGH_MRN`, `Enterprise_Master_Patient_Index`, `IncomingId`, `IncomingSite`; obtain MGH identity candidates, including institution-checked incoming MRN aliases. |
| `/storage/data/rpdr/mgh/raw/**/*_Dem.txt` | `EMPI`, `Date_of_Birth`, `Gender_Legal_Sex`; join through the RPDR EMPI. |

| Output field(s) | Source / how populated |
|---|---|
| `hospital` | Normalize EDW `hospital` to `bwh`/`mgh`; use `mgh` for MGH RPDR records. |
| `mrn_raw` | EDW `MRN` or RPDR `MGH_MRN`; also retain valid RPDR `IncomingId` when `IncomingSite=MGH` and `MGH_MRN` is missing, invalid, or different after normalization. |
| `mrn` | Standardized decimal-string form of `mrn_raw`, with surrounding whitespace and leading zeros removed. |
| `mrn_source` | `edw` or `mgh_rpdr`. |
| `mrn_source_field` | The actual source column: `MRN`, `MGH_MRN`, or `IncomingId`. This distinguishes incoming aliases from the hospital-specific MRN column. |
| `mrn_status` | Parsing/validation result for `mrn`. |
| `empi_raw` | EDW `EMPI` or RPDR `Enterprise_Master_Patient_Index`. |
| `empi` | Standardized decimal-string form of `empi_raw`; normalization preserves the identifier's numeric value. |
| `empi_status` | Parsing/validation result for `empi`. |
| `dob_raw`, `dob`, `dob_status` | EDW `DOB` or RPDR `Date_of_Birth`, preserving the original value and parsing it independently for each candidate. |
| `dob_source` | `edw` or `mgh_rpdr`, identifying the source of the DOB value; null when no DOB value was supplied. |
| `sex_raw`, `sex`, `sex_status` | EDW `sex` or RPDR `Gender_Legal_Sex`; preserve raw text and apply the shared recorded-sex mapping. |
| `sex_source` | `edw` or `mgh_rpdr`, identifying the source of the recorded-sex value; null when no value was supplied. |

**Notes**

Auxiliary HF data and the unreliable BWH RPDR pulls do not participate in
selection, demographic filling, or exclusions.

Neither MRN nor EMPI is unique in this table; retain rows with missing demographics.

Read `IncomingId` and `IncomingSite` during ingestion to recognize MGH MRN
aliases. `IncomingSite=EMP` is not an MGH MRN.

EDW `PatientID` is needed for the internal crosswalk-to-demographics join, but
does not need to be carried into the output table.


## 3. ECG identity and demographics

- **Script:** `src/datasets/private/resolve_identity_and_demographics.py`.
- **Inputs:** both stage-1 tables and shared stage 2.
- **Output:** `<hospital>/03_ecg_identity_and_demographics.parquet`.
- **Purpose:** The purpose of this module is to associate an EMPI, DOB, and sex for each ECG. We also aim to identify conflicts and exclusions.
- **Row:** one per inventoried ECG, identified by `ecg_key`.

There are three sources to pull from, which we prioritize as follows:

| Field | BWH | MGH |
|---|---|---|
| EMPI | EDW | EDW → MGH RPDR |
| DOB | EDW → ECG | MGH RPDR → EDW → ECG |
| Recorded sex | EDW → ECG | MGH RPDR → EDW → ECG |

DOB and sex get resolved independently, recording the source of each selected
value. Treat missing, unparseable, unknown, or unrecognized demographic values
as unavailable. If a source has no usable value for a field, try the next source
in that field's priority order. Conflicting usable values do not permit
fallback. Preserve the original values and their parsing/validation statuses.

Set `patient_metadata_eligible=True` only when all of the following five checks
pass; otherwise set it to `False` and record all applicable `exclusion_reasons`.

1. **Consistent MRN:** stage-1 `mrn_status` is `matched`: all three normalized
   candidates parse and agree. Exclude the ECG when `mrn_status` is `unresolved`
   or `conflict`. An MRN parsing failure does not itself exclude otherwise-valid
   ECGs from the same patient; patient-wide EMPI conflict exclusions still apply.
2. **Known, unambiguous EMPI:** an allowed source supplies an EMPI, and all
   usable identity mappings agree. The EMPI must also be absent from the set
   implicated in any other MRN's identity conflict. Conflicts within a source
   or between EDW and MGH RPDR exclude all ECGs linked to any implicated EMPI
   across both hospitals; source priority cannot override an identity conflict.
3. **Usable DOB and sex:** both fields are available under the priorities
   above. Missing or unusable ECG values may be filled from other ECGs of the same
   confidently mapped patient at the same hospital. Unknown or unusable
   required values remaining after the allowed filling fail this check.
4. **No conflict within the selected demographic source:** for each field,
   usable values from the selected source must agree for that patient within
   the hospital. A selected-source conflict at either hospital excludes all
   ECGs for that EMPI from both hospitals, even if the other hospital's values
   are consistent or a lower-priority source agrees with one value.
   Disagreement from lower-priority sources is recorded as an audit flag and
   does not itself exclude the patient.
5. **Valid chronology:** the ECG timestamp is parseable in `America/New_York`,
   and the selected DOB is on or before the local ECG date. A DOB after that
   date excludes that ECG. Apply no minimum or maximum age cutoff.

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Copied unchanged from stage 1. |
| `hospital` | Stage 1. |
| `relative_path` | Stage 1. |
| `ecg_group` | Stage 1. |
| `mrn` | Stage 1. |
| `empi`, `empi_source` | Select using the source-priority and identity-conflict rules above; leave `empi` null if missing or conflicting. |
| `dob`, `dob_source` | Select a consistent DOB using the hospital's agreed source priority; ECG fallback uses stage-1 `dob_ecg`. |
| `sex`, `sex_source` | Independently select recorded sex by the same priority; ECG fallback uses stage-1 `sex_ecg`. |
| `empi_status`, `dob_status`, `sex_status` | Whether each required value was selected, missing, invalid, or conflicting. |
| `conflict_flags` | Record identity conflicts, selected-source demographic conflicts, and lower-priority demographic disagreements distinctly. |
| `age_at_ecg_years` | Fractional years: `(ecg_datetime_local.date() - dob).days / 365.25`, using the selected DOB. Store without rounding; round only for reporting. |
| `chronology_valid` | Whether the dates are usable and DOB is on/before the ECG date; null when not evaluable. |
| `patient_metadata_eligible` | True only when all five metadata inclusion checks above pass; otherwise false. |
| `exclusion_reasons` | All failed checks from this stage, including relevant stage-1 `mrn_status`, `ecg_datetime_status`, and metadata-read failures. |


## 4. ECG labels

- **Script:** [src/datasets/private/extract_labels.py](../src/datasets/private/extract_labels.py).
- **Inputs:** stage-1 interpretation text, stage-3 eligibility for skipping work.
- **Output:** `<hospital>/04_ecg_labels.parquet`.
- **Row:** one per inventoried ECG, identified by `ecg_key`.

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Copied unchanged from stage 1. |
| `diagnosis_source` | Prefer `diagnosis_md`; fall back to `diagnosis_pc` when MD is blank or contains only signing/confirmation text. Apply the same availability check to PC; null if neither is usable. An uncertain or undetermined MD interpretation retains priority and does not permit fallback. |
| `AF` | Apply the AF rules to the selected diagnosis. |
| `AFL` | Apply the AFL rules to the selected diagnosis. |
| `AF_OR_AFL` | Nullable logical OR: true if either `AF` or `AFL` is true; false if both are false; null otherwise. |
| `SINUS` | Apply the SINUS rules to the selected diagnosis. Evaluate independently of `AF_OR_AFL`. |
| `label_extraction_status` | Successful, partial/ambiguous, missing interpretation, skipped, or error. |

**Notes**

Use the versioned extractor's `select_interpretation` function to choose the text
and source, then apply `classify`. Its comments and docstrings, together with the
[regression cases](../tests/test_rhythm_labels.py), define the labeling rules.
Record its `RULE_VERSION` in configuration and `summary.json`.


## 5. ECG features and QC

- **Script:** `src/datasets/private/process_waveforms.py`.
- **Inputs:** stage-1 signal headers, stage-3 eligibility, stage-4 labels, and
  original HD5 lead-I signals.
- **Outputs:** `<hospital>/05_ecg_features_and_qc.parquet` and a disposable
  processed-array cache under `.stage5_arrays/<hospital>/`.
- **Purpose:** read native lead I for calibration and QC, and compute the
  processed waveforms, beat/RR inputs, HR/HRV features, and QC results needed
  for modeling.
- **Row:** one per inventoried ECG, identified by `ecg_key`, including skipped ECGs.

Compute model inputs and signal QC on the first 10 seconds of each recording,
using the verified native sampling rate and window bounds defined below.
Condition the window once, detect R-peaks once, and reuse those peaks for beat
extraction and HR/HRV features.

Use the shared `python_model/pipeline.py` implementation for signal conditioning.
The current conditioning is a native-rate 40 Hz low-pass filter, resampling to
100 Hz, DC blocking, and per-window z-scoring. Record the pipeline version and
parameters in the saved configuration.

We save the following:

| Item| Tag | Contents and storage |
|---|---|---|
| Conditioned waveform | `trace` | The shared pipeline's 10-second, 100 Hz waveform: `float32`, shape `(1000,)`, z-scored units. Cache for stage-6 export when QC passes. Convert the selected 10-second window to mV using the verified source units. |
| TinyAF beat waveforms | `beats` | Consecutive R-to-R segments resampled by `stack_beats`: `float32`, shape `(20, 100)`, with unused beat slots zero-padded. Cache for stage-6 export when QC passes. |
| TinyAF RR inputs | `beat_rr_seconds` | The corresponding 20 RR slots from `stack_beats`, converted from samples to seconds by dividing by `processed_fs_hz`. `float32`, shape `(20,)`; unused entries are zero. `n_beats` identifies the populated prefix. Cache for stage-6 export when QC passes. |
| Full R-peak/RR sequences | — | Store `r_peak_indices` and `rr_intervals_ms` as list columns in the Parquet table below. |
| HR/HRV features and QC | — | Store scalar features, counts, QC measurements, statuses, and array locations in the Parquet table below. |

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Copied unchanged from stage 1. |
| `lead`, `native_n_samples` | Selected lead (`I`) and actual signal length read from HD5. |
| `native_fs_hz` | Native waveform sampling rate in Hz, derived from stage-1 `waveform_samplebase_raw` and `waveform_sampleexponent_raw` using the waveform-header rules in this stage's notes. Null if unavailable or invalid. |
| `voltage_scale_to_mv` | Multiplicative factor converting stored samples to mV, using stage-1 `voltageunits_raw` and the unit mapping in this stage's notes. Null if the conversion cannot be established. |
| `duration_seconds` | `native_n_samples / native_fs_hz` when the rate is valid. |
| `window_start_sample`, `window_end_sample` | First 10 seconds of the native waveform: `0` and `round(10 * native_fs_hz)`, respectively, using zero-based, end-exclusive bounds. Null when no usable window can be selected. |
| `processed_fs_hz` | Sampling rate of the conditioned trace and peak indices; currently `100`. |
| `waveform_processing_status` | Outcome of waveform loading, calibration, window selection, and conditioning: completed, skipped, or failed. Peak/feature failures are recorded separately. |
| `had_nonfinite` | Whether the calibrated native model window contains NaN or infinity; null if not evaluated. |
| `flatline_detected` | Whether any contiguous window of `ceil(2 * native_fs_hz)` samples has peak-to-peak amplitude at most `1e-6` mV, evaluated before filtering or normalization; null if not evaluated. |
| `max_abs_mv` | `max(abs(window_mv))` on the selected calibrated native window, before conditioning; null if the window is unavailable or non-finite. Apply the amplitude exclusion rule in this stage's notes. |
| `r_peak_indices` | Full corrected R-peak list from the shared detector, as sample indices into the saved conditioned trace. Empty if detection succeeds with no peaks; null if detection is skipped or fails. |
| `rr_intervals_ms` | Full sequence `diff(r_peak_indices) / processed_fs_hz * 1000`, with no padding or TinyAF segment limit. Null if detection is unavailable; empty if fewer than two peaks are found. |
| `n_r_peaks`, `n_rr_intervals`, `n_beats` | Counts of detected peaks, full RR intervals, and populated TinyAF beat slots, respectively. Counts are zero for evaluated empty results and null when the corresponding step was not completed. |
| `mean_rr_ms`, `sdnn_ms` | Mean and sample standard deviation (`ddof=1`) of the full `rr_intervals_ms` sequence, from `hr_hrv_ms`. Mean RR requires at least two peaks; SDNN requires at least three. Undefined results remain null. |
| `peak_detection_status`, `beat_extraction_status`, `rrstats_extraction_status` | Separate extraction outcomes, including skipped work, failed extraction, and unavailable required features. |
| `qc_pass`, `qc_reasons` | Result of the configured eligibility checks: true when all pass, false for an observed failure, and null when QC is not evaluated. Record applicable failure codes; skipped work cannot pass. |

**Notes**

We evaluate signal QC on the calibrated native model window before filtering or
normalization, and exclude an ECG for:

1. An unreadable/missing lead-I waveform, invalid shape, or sampling rate/voltage
   calibration that cannot be established. The current pipeline requires a
   finite sampling rate greater than 80 Hz.
2. A recording with `duration_seconds < 10`. Do not pad shorter recordings or
   restrict native sample counts to 2,500 or 5,000.
3. Any non-finite input sample, or non-finite values in required processed outputs.
4. A flat interval of at least two seconds, with peak-to-peak amplitude
   `<= 1e-6` mV.
5. `max_abs_mv > 10.0` mV, applied to both hospitals before filtering, resampling,
   DC removal, or z-scoring. This is an absolute-amplitude limit, not a
   peak-to-peak limit; exactly 10 mV passes this check. Exclude the ECG without
   clipping or repairing its waveform, and record `max_abs_mv_exceeded` in
   `qc_reasons`.
6. Failed conditioning or peak/beat extraction, invalid peak indices (not
   strictly increasing or outside the conditioned trace), nonpositive RR
   intervals, or no usable TinyAF beat segments.
7. Unavailable/non-finite mean RR or SDNN. At least three valid peaks are needed
   for both features. An SDNN of zero is valid.

No additional heart-rate or RR-variability bounds are applied.

Parse the native sampling headers as numbers. Set `native_fs_hz` to
`waveform_samplebase` only when `waveform_sampleexponent` equals zero and the
base is finite and greater than 80 Hz. Missing or malformed headers, nonzero
exponents, or an invalid base leave the rate null and fail waveform eligibility.
Do not infer sampling rate from waveform length or analysis-rate headers.

Trim and uppercase `voltageunits`; accept `MICROVOLTS` with a multiplicative
factor of `0.001` to mV, and `MILLIVOLTS` with a factor of `1`. Missing or
unrecognized units leave calibration unresolved and fail waveform eligibility.

Stage 5 may cache complete processed inputs for ECGs passing waveform QC so
conditioning and peak detection do not have to be repeated for export. The
cache uses bounded buffers and is not a model-facing artifact. Remove the
temporary cache only after both hospitals have been exported in stage 6 and the
permanent shards and their table references validated.

No native waveform arrays are saved here. The read-only source HD5 archives
are the source for inspecting raw waveforms.


## 6. ECG eligibility

- **Script:** `src/datasets/private/determine_eligibility.py`.
- **Inputs:** stages 3, 4, and 5 from both hospitals.
- **Outputs:** `<hospital>/06_ecg_eligibility.parquet` and permanent shards under
  `<hospital>/waveforms/`, containing only final eligible ECGs.
- **Row:** one per inventoried ECG, identified by `ecg_key`, including excluded ECGs.

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Copied unchanged from stage 3. |
| `empi` | Stage 3. |
| `patient_metadata_eligible` | Stage 3. |
| `label_eligible` | `AF_OR_AFL` is non-null in stage 4; either true or false is eligible. Individual `AF`/`AFL` labels may remain null when the combined endpoint is known. `SINUS` is additional annotation and does not change this check. |
| `waveform_eligible` | Stage-5 `qc_pass` is true; false or unevaluated QC cannot pass. |
| `eligible_before_hospital_dedup` | True only when `patient_metadata_eligible`, `label_eligible`, and `waveform_eligible` are all true. |
| `excluded_bwh_overlap` | For MGH, true if EMPI belongs to the retained BWH patient set; always false for BWH. |
| `eligible` | Final inclusion decision: `True` if this ECG is retained in the final cohort after all required identity, demographic, label, waveform-quality, and hospital-deduplication checks; `False` if excluded. |
| `exclusion_reasons` | Combined applicable metadata, label, waveform, and hospital-overlap failures. Skipped work does not invent new QC failures. |
| `waveform_locations` | Empty for excluded ECGs. For eligible ECGs, exactly three records with `representation` (`trace`, `beats`, `beat_rr_seconds`), hospital-relative `shard_path`, and zero-based `shard_row`. All three locations share a shard directory and row. |

**Notes**

First finalize BWH eligibility, including QC. Build its retained EMPI set and
then assess MGH overlap. A patient with only excluded BWH ECGs can remain in
MGH. Keep every row here so exclusions can be inspected.

### Eligible-only shard layout and integrity

Export eligible ECGs in stage-1 inventory order within each hospital, regardless
of table row order or worker completion order. Pack dense, aligned shards with
up to 50,000 ECG rows; a configured buffer-byte cap may produce smaller shards.
There are no slots or placeholders for excluded ECGs. Zero padding inside the
20 beat/RR slots of an included ECG remains part of the model-input definition.

Each numbered shard is a directory, for example:

```text
<hospital>/waveforms/000000/
    index.parquet           # shard_row: int64, ecg_key: string
    trace.npy               # float32, shape (N, 1000)
    beats.npy               # float32, shape (N, 20, 100)
    beat_rr_seconds.npy     # float32, shape (N, 20)
```

The four files have identical ECG order and row count. The index has consecutive
rows `0..N-1` and unique ECG keys. Every eligible ECG appears exactly once; no
excluded ECG, unreferenced row, or extra array file may appear. Keep native
sampling/calibration headers, window bounds, source references, and all QC
results in the stage tables; native-waveform `.npy` files are not produced.

Write each complete shard through a temporary directory and publish it only
when all four files are complete. Record SHA-256 checksums for these files in
`<hospital>/waveforms/checksums.json`, and record that manifest's checksum in
`summary.json`. Validate checksums, array types/shapes, key coverage, and all
stage-6 references before removing stage-5 scratch data. Hash verification is
an export/validation operation, not a per-example training operation.

Provide a shared loader with a bounded cache of memory-mapped shards and key
indexes. It must check the requested `ecg_key` against the indexed row before
returning any representation, reject mismatched locations and invalid shapes,
and avoid returning views whose backing map can be closed by cache eviction.
Optional file checksum verification on opening a shard supports dataset
integrity checks. Source audits against HD5 and the shared preprocessing
pipeline establish the original association between keys and array contents;
checksums alone do not establish that association.


## 7. Final cohort

- **Script:** `src/datasets/private/assign_splits.py`.
- **Inputs:** stage-6 inclusion decisions, joined to stages 1, 3, 4, and 5.
- **Output:** `<hospital>/07_final_cohort.parquet`.
- **Row:** one included ECG, identified by `ecg_key`. This is the model-facing manifest.

| Output field(s) | Source / how populated |
|---|---|
| `ecg_key` | Copied unchanged from included stage-6 rows. |
| `hospital` | Copied unchanged from stage 1 by joining included `ecg_key` values. |
| `relative_path` | Stage 1 by `ecg_key`. |
| `ecg_group` | Stage 1 by `ecg_key`. |
| `mrn`, `empi` | Stage 3. |
| `ecg_datetime_local` | Stage 1; timezone is recorded in configuration. |
| `dob`, `dob_source`, `sex`, `sex_source`, `empi_source`, `age_at_ecg_years` | Stage 3. |
| `AF`, `AFL`, `AF_OR_AFL`, `SINUS`, `diagnosis_source` | Stage 4. |
| `lead`, `native_n_samples`, `native_fs_hz`, `voltage_scale_to_mv` | Stage 5. |
| `window_start_sample`, `window_end_sample` | Stage 5; zero-based, end-exclusive bounds of the native window used for modeling. |
| `n_r_peaks`, `n_beats`, `mean_rr_ms`, `sdnn_ms` | Stage-5 feature results. |
| `waveform_locations` | Stage 6; all referenced outputs and their shared key indexes must exist and match this ECG. |
| `split` | Assign BWH EMPIs 70/10/20 to `train`, `validation`, `test`; MGH is `external_test`. Join the assignment back to all ECGs of each EMPI. |

**Notes**

Sort unique retained BWH EMPIs numerically while retaining their normalized
string representation. Shuffle once with `numpy.random.RandomState(42)`.
For `N` patients, assign the first `7*N // 10` to `train`, the next `N // 10`
to `validation`, and the remainder to `test`. All ECGs belonging to an EMPI
receive that patient's assignment. MGH is `external_test`. Save assignments
in the final manifest and record these conventions in configuration.

Use explicit waveform locations rather than inferring shard rows from manifest
order.

Retain only stage-6 rows with `eligible=True`.


## 8. Manuscript cohort statistics

- **Script:** `src/datasets/private/report_cohort_statistics.py`.
- **Input:** either `bwh/07_final_cohort.parquet` or
  `mgh/07_final_cohort.parquet`.
- **Outputs:** print the manuscript statistics and save the unrounded numeric
  results to `<hospital>/08_cohort_statistics.csv`.
- **Purpose:** summarize participant counts, recording counts, demographics,
  and recording-level rhythm prevalence from the final cohort.
- **Row:** one reporting group in the saved CSV.

| Reporting group | Included final-cohort rows |
|---|---|
| `BWH-Dev` | BWH `train` and `validation` combined. |
| `BWH-Test` | BWH held-out `test`. |
| `MGH` | MGH `external_test`. |

Compute every statistic within its reporting group.

For age, first average `age_at_ecg_years` over each participant's retained ECGs
in the group. Then compute the mean and sample standard deviation (`ddof=1`)
of those participant averages. Each participant receives equal weight,
regardless of their number of recordings. Count female sex once per participant
using the resolved `sex` value; require that value to be consistent across
their ECGs.

| Output field(s) | Statistic / calculation |
|---|---|
| `cohort` | `BWH-Dev`, `BWH-Test`, or `MGH`. |
| `participants_n` | Number of distinct EMPIs. |
| `recordings_n` | Number of distinct `ecg_key` values. |
| `segments_10s_n` | Number of retained 10-second segments; equal to `recordings_n`. |
| `age_mean_years`, `age_std_years` | Mean and sample SD across participant-average ages, as defined above. |
| `female_n`, `female_pct` | Number of participants with `sex=female`, and `100 * female_n / participants_n`. |
| `AF_n`, `AF_pct`, `AF_missing_n` | Number of recordings with `AF=True`, `100 * AF_n / recordings_n`, and number with `AF=null`. |
| `AFL_n`, `AFL_pct`, `AFL_missing_n` | Number of recordings with `AFL=True`, `100 * AFL_n / recordings_n`, and number with `AFL=null`. |
| `AF_OR_AFL_n`, `AF_OR_AFL_pct` | Number of recordings with `AF_OR_AFL=True`, and `100 * AF_OR_AFL_n / recordings_n`. The combined label must be known for every recording. |
| `SINUS_n`, `SINUS_pct`, `SINUS_missing_n` | Number of recordings with `SINUS=True`, `100 * SINUS_n / recordings_n`, and number with `SINUS=null`. |

**Notes**

Report the final cohort without additional exclusions. Rhythm labels are not
mutually exclusive, so their percentages need not sum to 100%.


## Configuration and checks

Use repository `config.json` for paths and processing rules; save its effective
contents as `config.snapshot.json`.

- `summary.json`: source roots, EDW/RPDR file list/checksums, code revision and
  working-tree state, completed stages, file/ECG/patient counts, completeness,
  exclusions by reason, overlap checks, and patient characteristics.
- `errors.jsonl`: stage, hospital, file, optional ECG group, and error details.
  Include unreadable files whose ECG counts cannot be determined.
- Validate unique `ecg_key` values in every ECG-level table, and unique
  `(hospital, relative_path, ecg_group)` values wherever those columns are kept.
  Verify each key against stage 1 and check that retained source fields stay
  unchanged. Join ECG tables on `ecg_key` without row
  multiplication.
- Check failed/excluded-record accounting, waveform references,
  shared shard indexes, eligible-only key coverage, and file checksums.
- Compare exported model inputs against the original HD5 source and shared pipeline.
- Require zero retained EMPI overlap between hospitals and among
  BWH splits. Patient counts are distinct EMPIs, not MRNs or files.
