from __future__ import annotations

import argparse
import csv
from pathlib import Path

import download_new_inaturalist as inat


ROOT = Path(__file__).resolve().parents[2]
TARGETS = (
    inat.TaxonSpec("basil", "Ocimum", "genus", 61399),
    inat.TaxonSpec("citrus", "Citrus", "genus", 54297),
)
NONCOMMERCIAL_LICENSES = {"cc-by-nc", "cc-by-nc-sa"}
LEGACY_CITRUS_LABELS = {"lemon", "orange"}


def remove_legacy_citrus_rows(path: Path) -> int:
    if not path.is_file():
        return 0

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        fieldnames = reader.fieldnames or inat.MANIFEST_COLUMNS
        rows = list(reader)

    kept = [row for row in rows if row.get("target_label") not in LEGACY_CITRUS_LABELS]
    removed = len(rows) - len(kept)
    if not removed:
        return 0

    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)
    temporary.replace(path)
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download research-grade iNaturalist Basil and Citrus observations"
    )
    parser.add_argument("--per-class", type=int, default=2000)
    parser.add_argument("--labels", nargs="*", choices=[target.label for target in TARGETS])
    parser.add_argument("--min-blur-score", type=float, default=inat.MIN_BLUR_SCORE)
    parser.add_argument("--allow-noncommercial", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record-rejections", action="store_true")
    args = parser.parse_args()
    if args.per_class <= 0 or args.min_blur_score < 0:
        parser.error("per-class must be positive and min-blur-score must be non-negative")

    selected = [target for target in TARGETS if not args.labels or target.label in args.labels]
    inat.TARGET_TAXA = list(TARGETS)
    inat.TAXA_REPORT = ROOT / "metadata" / "inaturalist_basil_citrus_taxa.csv"
    if args.allow_noncommercial:
        inat.ALLOWED_LICENSES.update(NONCOMMERCIAL_LICENSES)

    resolved = []
    report = []
    for target in selected:
        taxon = inat.resolve_taxon(target)
        total = inat.observation_total(int(taxon["id"]), "research")
        print(
            f"{target.label}: {target.name} taxon_id={taxon['id']} "
            f"research observations with allowed photos={total}"
        )
        report.append(
            {
                "label": target.label,
                "requested_name": target.name,
                "requested_rank": target.rank,
                "taxon_id": taxon["id"],
                "resolved_name": taxon.get("name", ""),
                "resolved_rank": taxon.get("rank", ""),
                "is_active": taxon.get("is_active", ""),
                "quality_totals": f"research:{total}",
            }
        )
        resolved.append((target, taxon, {"research": total}))

    inat.write_taxa_report(report)
    if args.dry_run:
        print(f"wrote {inat.TAXA_REPORT}")
        return

    removed = remove_legacy_citrus_rows(inat.MANIFEST_PATH)
    print(f"removed {removed} legacy lemon/orange manifest rows")
    ids, hashes, counts = inat.read_existing()
    args.quality_grades = ["research"]
    for target, taxon, totals in resolved:
        count_key = inat.taxon_count_key(target.label, target.name)
        added = inat.collect_taxon(
            target,
            taxon,
            totals,
            args,
            ids,
            hashes,
            counts,
            args.per_class,
        )
        print(f"{target.label}: downloaded {added}; total={counts[count_key]}/{args.per_class}")

    print(f"manifest: {inat.MANIFEST_PATH}")
    print("next: .venv/bin/python src/data/01_enrich_metadata.py")


if __name__ == "__main__":
    main()
