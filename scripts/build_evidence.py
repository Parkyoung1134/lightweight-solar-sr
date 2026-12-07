"""Rebuild the CSV evidence and selected image comparisons from local BasicSR results.

Run from the original BasicSR checkout:
    python research/RSTB_HBCT_Detail_Branch/scripts/build_evidence.py

From a standalone copy:
    python scripts/build_evidence.py --source-root /path/to/BasicSR

Requires Pillow only for the qualitative image panels. The original large result
directories and model checkpoints stay in their existing locations.
"""

from __future__ import annotations

import ast
import argparse
import csv
import hashlib
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = next((parent for parent in Path(__file__).resolve().parents if (parent / "results").is_dir()), None)
OUT = Path(__file__).resolve().parents[1]
METRICS = OUT / "quantitative"
QUAL = OUT / "qualitative"
EXPECTED_COUNT = 4225
SAMPLE_IDS = (21, 87, 2258, 4224)

IMAGE_RE = re.compile(
    r"🔍 (\d+): PSNR=([-\d.]+), SSIM=([-\d.]+), "
    r"RMSE=([-\d.]+), MAE=([-\d.]+)"
)
FINAL_RE = re.compile(r"Final average metrics: (\{[^\n]+\})")

# Short names are stable labels for comparing repeated runs and checkpoints.
LABELS = {
    "test_test_swinir_baseline_20250918_165607": "SwinIR_6RSTB",
    "test_SwinIRR4RSTB_20251016_163730": "R4RSTB_Detail",
    "test_hbct3_1_20250918_172301": "R3HBCT1_Detail_43056",
    "test_swinir3_hbct1_2_20250919_111259": "R3HBCT1_Detail_55016",
    "test_swinir3_hbct1_2_last_20250919_111909": "R3HBCT1_Detail_latest",
    "test_SwinIRR3HBCT1_param_v1_20250924_114230": "R3HBCT1_Detail_param_v1",
    "test_SwinIRR3HBCT_Solar_20250925_142148": "R3HBCT_Solar",
    "test_SwinIR_ESA_Only_Test_20251014_020228": "R3HBCT1_ESA_only",
    "test_SwinIR_ESA_Only_Test_20251017_124055": "R3HBCT1_ours_real_59800",
    "test_our_real_20251017_155302": "R3HBCT1_ours_real_latest",
    "test_edsr_solar_20251014_185759": "EDSR_reference",
    "test_rcan_solar_20251015_151850": "RCAN_reference",
    "test_EDSR_Solar_Test_20251013_231412": "EDSR_other_test_count",
    "test_SwinIRR3HBCT1_Test_20251013_234015": "R3HBCT1_other_test_count",
    "test_SwinIRR3HBCT1_param_v1_20250924_120329": "R3HBCT1_incomplete",
}

# Result locations are used only to copy a small, matched visual sample set.
IMAGE_ROOTS = {
    "SwinIR_6RSTB": "results/swinir/visualization",
    "R4RSTB_Detail": "results/wo HBCT/SwinIRR4RSTB/visualization",
    "R3HBCT1_Detail_55016": "results/swinir3_hbct1_2/visualization",
    "R3HBCT_Solar": "results/SwinIRR3HBCT_Solar/visualization",
}
DISPLAY_NAMES = {
    "SwinIR_6RSTB": "SwinIR 6 RSTB",
    "R4RSTB_Detail": "4 RSTB + detail",
    "R3HBCT1_Detail_55016": "3 RSTB + HBCT + detail",
    "R3HBCT_Solar": "3 RSTB + HBCT Solar",
}


def field(text: str, name: str, default: str = "") -> str:
    match = re.search(r"^\s+" + re.escape(name) + r": (.+)$", text, re.M)
    return match.group(1).strip() if match else default


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect() -> tuple[list[dict], list[dict], list[dict]]:
    summaries, per_image, manifest = [], [], []
    for log in sorted((ROOT / "results").rglob("*.log")):
        text = log.read_text(encoding="utf-8", errors="replace")
        label = LABELS.get(log.stem, log.stem)
        matches = IMAGE_RE.findall(text)
        finals = FINAL_RE.findall(text)
        relative = log.relative_to(ROOT).as_posix()
        sha = hashlib.sha256(log.read_bytes()).hexdigest()
        network = re.search(r"  network_g:\[\n    type: (.+)$", text, re.M)
        status = (
            "complete_4225"
            if len(matches) == EXPECTED_COUNT and len(finals) == 1
            else "incomplete" if not finals else "different_record_count"
        )
        manifest.append({
            "experiment_id": label,
            "status": status,
            "per_image_records": len(matches),
            "source_log": relative,
            "source_log_sha256": sha,
            "network_type": network.group(1) if network else "",
            "checkpoint": field(text, "pretrain_network_g"),
            "test_lq": field(text, "dataroot_lq"),
            "test_gt": field(text, "dataroot_gt"),
        })
        if status != "complete_4225":
            continue

        # Every selected log must cover the same IDs exactly once.
        ids = [int(row[0]) for row in matches]
        if len(set(ids)) != EXPECTED_COUNT or set(ids) != set(range(EXPECTED_COUNT)):
            raise ValueError(f"Unexpected image IDs in {relative}")
        metrics = ast.literal_eval(finals[0])
        for sample_id, psnr, ssim, rmse, mae in matches:
            per_image.append({
                "experiment_id": label, "sample_id": int(sample_id),
                "psnr": psnr, "ssim": ssim, "rmse": rmse, "mae": mae,
                "source_log": relative,
            })
        summaries.append({
            "experiment_id": label,
            "network_type": network.group(1) if network else "",
            "checkpoint": field(text, "pretrain_network_g"),
            "samples": EXPECTED_COUNT,
            "psnr": metrics["psnr"], "ssim": metrics["ssim"],
            "rmse": metrics["rmse"], "mae": metrics["mae"],
            "source_log": relative,
            "source_log_sha256": sha,
        })
    return summaries, per_image, manifest


def build_panels() -> list[dict]:
    QUAL.mkdir(parents=True, exist_ok=True)
    rows = []
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    names = [("GT", None), *[(label, root) for label, root in IMAGE_ROOTS.items()]]
    tile_size, title_h = 200, 32
    for sample_id in SAMPLE_IDS:
        panel = Image.new("RGB", (tile_size * len(names), tile_size + title_h), "white")
        draw = ImageDraw.Draw(panel)
        for index, (label, relative_root) in enumerate(names):
            root = ROOT / (relative_root or IMAGE_ROOTS["SwinIR_6RSTB"])
            image_path = root / ("gt/SolarTest" if label == "GT" else "SolarTest") / f"{sample_id}.png"
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            with Image.open(image_path) as source:
                image = source.convert("RGB")
                if image.size != (tile_size, tile_size):
                    raise ValueError(f"Unexpected image size: {image_path}: {image.size}")
                panel.paste(image, (index * tile_size, title_h))
            draw.text((index * tile_size + 5, 7), DISPLAY_NAMES.get(label, label), fill="black", font=font)
            rows.append({
                "sample_id": sample_id, "model": label,
                "source_image": image_path.relative_to(ROOT).as_posix(),
                "panel": f"qualitative/sample_{sample_id}.png",
            })
        panel.save(QUAL / f"sample_{sample_id}.png", optimize=True)
    return rows


def main() -> None:
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="BasicSR checkout containing results/")
    args = parser.parse_args()
    if args.source_root is not None:
        ROOT = args.source_root.resolve()
    if ROOT is None or not (ROOT / "results").is_dir():
        parser.error("Provide --source-root pointing to the BasicSR checkout with results/")
    summaries, per_image, manifest = collect()
    write_csv(METRICS / "summary.csv", list(summaries[0]), summaries)
    write_csv(METRICS / "per_image.csv", list(per_image[0]), per_image)
    write_csv(METRICS / "source_manifest.csv", list(manifest[0]), manifest)
    write_csv(QUAL / "image_sources.csv", ["sample_id", "model", "source_image", "panel"], build_panels())
    print(f"{len(summaries)} comparable runs, {len(per_image)} image metrics, {len(manifest)} source logs")


if __name__ == "__main__":
    main()
