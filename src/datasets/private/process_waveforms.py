"""Stage 5: derive shared-pipeline QC/features and cache complete processed inputs."""
from . import common as c
from .scrape_ecg_metadata import bounded_map
from .waveform_shards import ShardWriter
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import math
import multiprocessing
from pathlib import Path

import h5py
import hdf5plugin  # Each spawned worker must register the archive's Zstandard filter.
import numpy as np
import pyarrow as pa
from python_model import pipeline

SCHEMA = pa.schema([
    ("ecg_key", pa.string()), ("lead", pa.string()), ("native_n_samples", pa.int64()),
    *((name, pa.float64()) for name in ("native_fs_hz", "voltage_scale_to_mv", "duration_seconds")),
    ("window_start_sample", pa.int64()), ("window_end_sample", pa.int64()), ("processed_fs_hz", pa.float64()),
    ("waveform_processing_status", pa.string()), ("had_nonfinite", pa.bool_()), ("flatline_detected", pa.bool_()),
    ("max_abs_mv", pa.float64()), ("r_peak_indices", pa.list_(pa.int64())), ("rr_intervals_ms", pa.list_(pa.float64())),
    *((name, pa.int64()) for name in ("n_r_peaks", "n_rr_intervals", "n_beats")),
    ("mean_rr_ms", pa.float64()), ("sdnn_ms", pa.float64()),
    *((name, pa.string()) for name in ("peak_detection_status", "beat_extraction_status", "rrstats_extraction_status")),
    ("qc_pass", pa.bool_()), ("qc_reasons", pa.list_(pa.string())),
])


def calibration(ecg, settings):
    try:
        base = float(ecg["waveform_samplebase_raw"])
        exponent = float(ecg["waveform_sampleexponent_raw"])
        fs = base if math.isfinite(base) and base > settings["minimum_native_fs_exclusive"] and exponent == 0 else None
    except (TypeError, ValueError, OverflowError):
        fs = None
    units = ecg["voltageunits_raw"]
    scale = settings["voltage_scale_to_mv"].get(units.strip().upper()) if units else None
    return fs, scale


def has_flatline(values, width, tolerance):
    """Sliding extrema in O(n), including windows touching either boundary."""
    low, high = deque(), deque()
    for i, value in enumerate(values):
        while low and values[low[-1]] >= value:
            low.pop()
        while high and values[high[-1]] <= value:
            high.pop()
        low.append(i)
        high.append(i)
        while low[0] <= i - width:
            low.popleft()
        while high[0] <= i - width:
            high.popleft()
        if i >= width - 1 and values[high[0]] - values[low[0]] <= tolerance:
            return True
    return False


def empty_row(key, settings):
    row = dict.fromkeys(SCHEMA.names)
    row.update(ecg_key=key, lead=settings["lead"], processed_fs_hz=settings["processed_fs_hz"],
               waveform_processing_status="skipped", peak_detection_status="skipped",
               beat_extraction_status="skipped", rrstats_extraction_status="skipped",
               qc_reasons=[])
    return row


def analyze_native(native, ecg, settings):
    """Evaluate one loaded waveform, returning metadata, arrays, and read/extraction errors."""
    row, arrays, errors = empty_row(ecg["ecg_key"], settings), {}, []
    row["waveform_processing_status"] = "failed"
    row["qc_pass"] = False
    reasons = row["qc_reasons"]
    fs, scale = calibration(ecg, settings)
    row.update(native_fs_hz=fs, voltage_scale_to_mv=scale)
    if fs is None:
        reasons.append("invalid_sampling_rate")
    if scale is None:
        reasons.append("unknown_voltage_units")
    if native.ndim != 1 or native.dtype.kind not in "iuf":
        reasons.append("invalid_waveform_shape_or_dtype")
        return row, arrays, errors
    row["native_n_samples"] = len(native)
    if fs is not None:
        row["duration_seconds"] = len(native) / fs
        if row["duration_seconds"] < settings["seconds"]:
            reasons.append("recording_too_short")
    if reasons:
        return row, arrays, errors
    end = round(settings["seconds"] * fs)
    row.update(window_start_sample=0, window_end_sample=end)
    window = native[:end].astype(np.float64) * scale
    row["had_nonfinite"] = not bool(np.isfinite(window).all())
    if row["had_nonfinite"]:
        reasons.append("nonfinite_native_window")
        return row, arrays, errors
    row["max_abs_mv"] = float(np.max(np.abs(window)))
    row["flatline_detected"] = has_flatline(window, math.ceil(settings["flatline_seconds"] * fs), settings["flatline_tolerance_mv"])
    if row["flatline_detected"]:
        reasons.append("flatline_detected")
    if row["max_abs_mv"] > settings["max_abs_mv"]:
        reasons.append("max_abs_mv_exceeded")
    if reasons:
        return row, arrays, errors
    try:
        trace = pipeline.condition(window, fs)
        if trace.shape != (1000,) or not np.isfinite(trace).all():
            raise ValueError("invalid conditioned trace")
        arrays["trace"] = trace
        row["waveform_processing_status"] = "completed"
    except Exception as exc:
        reasons.append("conditioning_failed")
        errors.append(("conditioning_failed", str(exc)))
        return row, arrays, errors
    try:
        peaks = pipeline.detect_r_peaks(trace, settings["processed_fs_hz"], method=settings["peak_method"], correct_artifacts=settings["correct_artifacts"])
        if (peaks.ndim != 1 or peaks.dtype.kind not in "iu" or np.any(peaks[1:] <= peaks[:-1])
                or np.any(peaks < 0) or np.any(peaks >= len(trace))):
            raise ValueError("invalid peak indices")
        rr = np.diff(peaks).astype(np.float64) / settings["processed_fs_hz"] * 1000
        if not np.isfinite(rr).all() or np.any(rr <= 0):
            raise ValueError("invalid RR intervals")
        row.update(r_peak_indices=peaks.tolist(), rr_intervals_ms=rr.tolist(), n_r_peaks=len(peaks),
                   n_rr_intervals=len(rr), peak_detection_status="completed")
    except Exception as exc:
        row["peak_detection_status"] = "failed"
        reasons.append("peak_detection_failed")
        errors.append(("peak_detection_failed", str(exc)))
        return row, arrays, errors
    try:
        beats, rr_samples, n_beats = pipeline.stack_beats(trace, fs=settings["processed_fs_hz"], peaks=peaks)
        rr_seconds = rr_samples / settings["processed_fs_hz"]
        if beats.shape != (20, 100) or rr_seconds.shape != (20,) or not np.isfinite(beats).all() or not np.isfinite(rr_seconds).all():
            raise ValueError("invalid beat outputs")
        row.update(n_beats=n_beats, beat_extraction_status="completed" if n_beats else "unavailable")
        arrays.update(beats=beats, beat_rr_seconds=rr_seconds.astype(np.float32))
        if not n_beats:
            reasons.append("no_usable_beats")
    except Exception as exc:
        row["beat_extraction_status"] = "failed"
        reasons.append("beat_extraction_failed")
        errors.append(("beat_extraction_failed", str(exc)))
    try:
        features = pipeline.hr_hrv_ms(peaks, settings["processed_fs_hz"])
        for field, value in zip(("mean_rr_ms", "sdnn_ms"), features):
            if np.isfinite(value):
                row[field] = float(value)
            else:
                reasons.append(field + "_unavailable")
        row["rrstats_extraction_status"] = "completed" if np.isfinite(features).all() else "unavailable"
    except Exception as exc:
        row["rrstats_extraction_status"] = "failed"
        reasons.append("rrstats_extraction_failed")
        errors.append(("rrstats_extraction_failed", str(exc)))
    row["qc_pass"] = not reasons
    return row, arrays, errors


def process_ecg(job, *, sources, settings):
    ecg, identity, labels = job
    if not identity["patient_metadata_eligible"] or labels["AF_OR_AFL"] is None:
        return empty_row(ecg["ecg_key"], settings), {}, []
    try:
        with h5py.File(Path(sources[ecg["hospital"]]["root"]) / ecg["relative_path"], "r") as handle:
            native = handle[ecg["ecg_group"]][settings["lead"]][()]
    except Exception as exc:
        row = empty_row(ecg["ecg_key"], settings)
        row.update(waveform_processing_status="failed", qc_pass=False, qc_reasons=["waveform_read_failed"])
        row["native_fs_hz"], row["voltage_scale_to_mv"] = calibration(ecg, settings)
        if row["native_fs_hz"] is None:
            row["qc_reasons"].append("invalid_sampling_rate")
        if row["voltage_scale_to_mv"] is None:
            row["qc_reasons"].append("unknown_voltage_units")
        return row, {}, [("waveform_read_failed", str(exc))]
    return analyze_native(np.asarray(native), ecg, settings)


def validate_settings(settings):
    if (settings["storage_layout"] != "aligned_eligible_v1" or settings["save_native_waveform"] is not False
            or settings["temporary_root"] != ".stage5_arrays" or settings["checksum"] != "sha256"):
        raise ValueError("unsupported waveform storage configuration")
    shared = dict(seconds=pipeline.SECONDS, processed_fs_hz=pipeline.TARGET_FS, lowpass_hz=pipeline.LOWPASS_HZ,
                  lowpass_order=pipeline.LOWPASS_ORDER, dc_block_pole=pipeline.POLE_A,
                  beat_width=pipeline.BEAT_W, max_beats=pipeline.MAX_BEATS, lead="I")
    if any(settings[key] != value for key, value in shared.items()):
        raise ValueError("waveform configuration differs from the shared pipeline")
    if not 1 <= settings["workers"] <= 32 or not settings["workers"] <= settings["max_in_flight"] <= 64:
        raise ValueError("invalid waveform worker bounds")
    if not 1 <= settings["shard_rows"] <= 50000 or settings["shard_buffer_bytes"] < 1:
        raise ValueError("invalid shard bounds")


def run(root, config_path="config.json"):
    with c.stage_run(root, config_path, 5, [1, 3, 4]) as (config, info):
        settings = config["waveforms"]
        validate_settings(settings)
        info.update(pipeline_version=settings["pipeline_version"], workers=settings["workers"], hospitals={})
        for hospital in c.HOSPITALS:
            cache_root = Path(root) / ".stage5_arrays" / hospital
            shards = ShardWriter(cache_root, settings["shard_rows"], settings["shard_buffer_bytes"], prefix="")
            counts, reasons = Counter(), Counter()
            jobs = c.joined_rows(root, hospital, [1, 3, 4], {
                1: ["ecg_key", "hospital", "relative_path", "ecg_group", "voltageunits_raw", "waveform_samplebase_raw", "waveform_sampleexponent_raw"],
                3: ["ecg_key", "patient_metadata_eligible"], 4: ["ecg_key", "AF_OR_AFL"],
            })
            worker = partial(process_ecg, sources=config["sources"], settings=settings)
            def records():
                with ProcessPoolExecutor(max_workers=settings["workers"], mp_context=multiprocessing.get_context("spawn")) as pool:
                    for job, (row, arrays, errors) in bounded_map(pool, worker, jobs, settings["max_in_flight"]):
                        if row["qc_pass"] is True:
                            shards.add(row["ecg_key"], arrays)
                        ecg = job[0]
                        for code, message in errors:
                            c.log_error(root, 5, hospital, ecg["relative_path"], ecg["ecg_group"], code, RuntimeError(message))
                        counts["rows"] += 1
                        counts["passed" if row["qc_pass"] is True else "failed" if row["qc_pass"] is False else "skipped"] += 1
                        reasons.update(row["qc_reasons"])
                        if counts["rows"] % 10000 == 0:
                            print(f"stage 5 {hospital}: {dict(counts)}", flush=True)
                        yield row
                shards.close()
            c.write_rows(c.path(root, 5, hospital), SCHEMA, records())
            info["hospitals"][hospital] = dict(counts=dict(counts), qc_reasons=dict(reasons), temporary_shards=len(shards.shards), cached_ecgs=shards.rows)


if __name__ == "__main__":
    args = c.cli(__doc__)
    run(args.root, args.config)
