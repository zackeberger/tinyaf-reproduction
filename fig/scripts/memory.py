#!/usr/bin/env python3
"""Plot a provisional Flash/RAM breakdown for optimized C TinyAF-S.

All KB values use 1,000 bytes. These are source-based allocations and a supplied
Flash estimate, not measurements on Quanta's device. No external data is needed.

Flash:
  * Assume the supplied 18 KB total means 18,000 bytes. "Code" is shorthand for
    the residual after subtracting the parameters, including linked supporting
    code, filter coefficients, and other non-model constants. This allocation
    assumes those dependencies are in the supplied total; a device linker map
    is needed to confirm their actual size and inclusion.
  * TINYAF_S_weights.h declares 1,279 float32 parameters: 5,116 bytes.

RAM (tinyaf.h, TINYAF_OPTIMIZED=1, default capacities, 4-byte float/int):
  * One caller-owned uint16_t[2560] input buffer: 5,120 bytes. Include it once;
    it may already exist in the device's acquisition firmware.
  * TinyAFWorkspace: 14,824 bytes, statically allocated by predict_c.
  * Processed ECG Buffer: trace[1000] (4,000) + peaks[128] (512) = 4,512 bytes.
    The display label includes the peak indices as well as the conditioned ECG.
  * Preprocessing + Inference: the 10,312-byte scratch union,
    sized by its largest member, filter[2578]. Inference reuses 4,800 bytes
    of that same storage. The union members must not be added together.
  * Input + workspace = 19,944 bytes. Runtime call stack, result/output storage,
    acquisition double buffers, and other firmware state are excluded. There
    is no inference-time heap allocation. Quanta must measure the complete peak.

The two stacked bars follow the presentation idea in MicroNets, Figure 2:
https://proceedings.mlsys.org/paper_files/paper/2021/file/c4d41d9619462c534b7b61d1f772385e-Paper.pdf#page=3

Writes ``memory.png`` and ``memory.pdf`` to ``fig/outputs`` by default.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


BYTES_PER_KB = 1000
FLASH_ESTIMATE_BYTES = 18_000
MODEL_PARAMETER_BYTES = 1279 * 4
INPUT_BYTES = 2560 * 2
TRACE_BYTES = 1000 * 4
PEAK_INDEX_BYTES = 128 * 4
SHARED_SCRATCH_BYTES = (2560 + 18) * 4
PROCESSED_ECG_BYTES = TRACE_BYTES + PEAK_INDEX_BYTES

TINYAF_COLOR = "#5BA3D6"
CODE_COLOR = "#B6BCC6"
# RAM progresses from pale blue input to the TinyAF blue workspace.
# Lighter tints of TinyAF blue: 20% and 50% blue blended with white.
INPUT_COLOR = "#DEEDF7"
PROCESSED_ECG_COLOR = "#ADD1EA"
WORKSPACE_COLOR = TINYAF_COLOR
TEXT_COLOR = "#202020"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
FONT_PATH = Path(__file__).resolve().parents[1] / "fonts" / "eb-garamond" / "EBGaramond.ttf"


def configure_style() -> None:
    """Use the bundled EB Garamond font for the TinyAF figures."""
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams.update(
        {
            "font.family": "EB Garamond",
            "font.size": 12,
            "axes.labelsize": 20,
            "xtick.labelsize": 18,
            "ytick.labelsize": 16,
            "axes.linewidth": 0.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_figure() -> tuple[plt.Figure, plt.Axes]:
    """Stack disjoint allocations, counting shared RAM only once."""
    configure_style()
    fig, axis = plt.subplots(figsize=(7.2, 5.0))
    flash_segments = (
        ("Code", FLASH_ESTIMATE_BYTES - MODEL_PARAMETER_BYTES, CODE_COLOR),
        ("Model\nParameters", MODEL_PARAMETER_BYTES, TINYAF_COLOR),
    )
    ram_segments = (
        ("Input ECG\nBuffer", INPUT_BYTES, INPUT_COLOR),
        ("Processed ECG\nBuffer", PROCESSED_ECG_BYTES, PROCESSED_ECG_COLOR),
        ("Preprocessing\n+ Inference", SHARED_SCRATCH_BYTES, WORKSPACE_COLOR),
    )

    for x, segments in ((0, flash_segments), (1, ram_segments)):
        bottom = 0.0
        for label, size_bytes, color in segments:
            height = size_bytes / BYTES_PER_KB
            axis.bar(
                x, height, bottom=bottom, width=0.68,
                color=color, edgecolor="white", linewidth=1.0, zorder=2,
            )
            axis.text(
                x, bottom + height / 2, f"{label}\n({height:.2f} KB)",
                ha="center", va="center", fontsize=14, color=TEXT_COLOR,
                linespacing=1.2,
            )
            bottom += height
        axis.annotate(
            f"{bottom:.2f} KB", (x, bottom),
            xytext=(0, 7), textcoords="offset points",
            ha="center", va="bottom", fontsize=14, color=TEXT_COLOR,
        )

    axis.set_ylabel("Memory (KB)", labelpad=8)
    axis.set_xticks((0, 1), ("Flash", "RAM"))
    axis.set_xlim(-0.6, 1.6)
    axis.set_ylim(0, 22)
    axis.set_yticks(range(0, 21, 5))
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(axis="x", length=0, pad=8)

    fig.tight_layout()
    return fig, axis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig, _ = make_figure()
    for extension in ("pdf", "png"):
        fig.savefig(
            args.output_dir / f"memory.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
