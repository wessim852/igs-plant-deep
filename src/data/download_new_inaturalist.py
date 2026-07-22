from __future__ import annotations

import argparse
import csv
import hashlib
import mimetypes
import random
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
INAT_API = "https://api.inaturalist.org/v1"
DATASET_ROOT = ROOT / "dataset"
MANIFEST_PATH = ROOT / "metadata" / "combined_manifest.csv"
TAXA_REPORT = ROOT / "metadata" / "inaturalist_new_class_taxa.csv"

PER_PAGE = 200
MIN_WIDTH = 320
MIN_HEIGHT = 320
MIN_BLUR_SCORE = 30.0
MAX_PHOTOS_PER_OBSERVATION = 1
ALLOWED_LICENSES = {"cc0", "cc-by", "cc-by-sa"}
DEFAULT_QUALITY_GRADES = ["research", "needs_id", "casual"]
HEADERS = {"User-Agent": "tunisia-plant-classification-dataset/1.0"}
PHENOLOGY_VALUES = {
    "flowering": 13,
    "fruiting": 14,
    "flower_budding": 15,
    "no_evidence": 21,
}

MANIFEST_COLUMNS = [
    "image_id",
    "target_label",
    "source",
    "requested_species",
    "returned_species",
    "source_record_id",
    "photo_or_media_id",
    "source_url",
    "image_url",
    "photo_license",
    "attribution",
    "country",
    "place_guess",
    "width",
    "height",
    "file_size_bytes",
    "sha256",
    "local_path",
    "download_status",
    "rejection_reason",
]


@dataclass(frozen=True)
class TaxonSpec:
    label: str
    name: str
    rank: str
    taxon_id: int | None = None


# Species are exact when the class is exact. Genus/family taxa are intentional
# for broad production labels like rose, orchid, cactus, mint, and tulip.
TARGET_TAXA = [
    TaxonSpec("aloe_vera", "Aloe vera", "species"),
    TaxonSpec("apricot", "Prunus armeniaca", "species"),
    TaxonSpec("areca_palm", "Chrysalidocarpus lutescens", "species"),
    TaxonSpec("basil", "Ocimum", "genus", 61399),
    TaxonSpec("bay_laurel", "Laurus nobilis", "species"),
    TaxonSpec("bougainvillea", "Bougainvillea", "genus"),
    TaxonSpec("cactus", "Cactaceae", "family", 47903),
    TaxonSpec("camellia_japonica", "Camellia japonica", "species"),
    TaxonSpec("chamomile", "Matricaria chamomilla", "species"),
    TaxonSpec("chamomile", "Chamaemelum nobile", "species"),
    TaxonSpec("damask_rose", "Rosa × damascena", "hybrid", 1455863),
    TaxonSpec("fig", "Ficus carica", "species"),
    TaxonSpec("grapevine", "Vitis vinifera", "species"),
    TaxonSpec("hibiscus", "Hibiscus", "genus"),
    TaxonSpec("lavender", "Lavandula", "genus"),
    TaxonSpec("lemon_balm", "Melissa officinalis", "species"),
    TaxonSpec("mint", "Mentha", "genus"),
    TaxonSpec("monstera", "Monstera", "genus"),
    TaxonSpec("mulberry", "Morus", "genus"),
    TaxonSpec("oleander", "Nerium oleander", "species"),
    TaxonSpec("orchid", "Orchidaceae", "family"),
    TaxonSpec("peace_lily", "Spathiphyllum", "genus"),
    TaxonSpec("peperomia", "Peperomia", "genus"),
    TaxonSpec("plum", "Prunus domestica", "species"),
    TaxonSpec("pomegranate", "Punica granatum", "species"),
    TaxonSpec("rose", "Rosa", "genus"),
    TaxonSpec("rosemary", "Salvia rosmarinus", "species"),
    TaxonSpec("rubber_plant", "Ficus elastica", "species"),
    TaxonSpec("scented_geranium", "Pelargonium graveolens", "species"),
    TaxonSpec("snake_plant", "Sansevieria trifasciata", "species"),
    TaxonSpec("spider_plant", "Chlorophytum comosum", "species"),
    TaxonSpec("strawberry", "Fragaria × ananassa", "hybrid"),
    TaxonSpec("thyme", "Thymus vulgaris", "species"),
    TaxonSpec("tulip", "Tulipa", "genus"),
    TaxonSpec("zz_plant", "Zamioculcas zamiifolia", "species"),
]


def normalize_name(value: str) -> str:
    return value.lower().replace("×", "x").strip()


def normalize_license(value: str | None) -> str | None:
    if not value:
        return None
    text = value.strip().lower().replace("_", "-").replace(" ", "-")
    if "creativecommons.org/publicdomain/zero" in text:
        return "cc0"
    if text.startswith("cc0"):
        return "cc0"
    for license_code in ("by-nc-nd", "by-nc-sa", "by-nc", "by-nd", "by-sa", "by"):
        if f"creativecommons.org/licenses/{license_code}" in text or text.startswith(f"cc-{license_code}"):
            return f"cc-{license_code}"
    return text


def is_allowed_license(value: str | None) -> bool:
    normalized = normalize_license(value)
    return bool(normalized and normalized in ALLOWED_LICENSES)


def allowed_photos(observation: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        photo
        for photo in observation.get("photos") or []
        if is_allowed_license(photo.get("license_code"))
    ][:MAX_PHOTOS_PER_OBSERVATION]


def request_json(url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    for attempt in range(1, 9):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=60)
            if response.status_code == 403:
                wait = min(900, 30 * (2 ** (attempt - 1))) + random.randint(5, 25)
                tqdm.write(f"HTTP 403 from API; waiting {wait}s ({attempt}/8)")
                time.sleep(wait)
                continue
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After")
                try:
                    wait = int(retry_after) if retry_after else 120
                except ValueError:
                    wait = 120
                wait += random.randint(5, 20)
                tqdm.write(f"HTTP 429 from API; waiting {wait}s")
                time.sleep(wait)
                continue
            response.raise_for_status()
            return response.json()
        except requests.RequestException as error:
            if attempt == 8:
                raise
            wait = min(300, 15 * attempt) + random.randint(2, 15)
            tqdm.write(f"API error: {error}; waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("API request failed")


def request_image(url: str, description: str) -> tuple[bytes, str]:
    for attempt in range(1, 6):
        try:
            response = requests.get(url, headers=HEADERS, timeout=90, stream=True)
            if response.status_code in {403, 429}:
                wait = min(600, 20 * (2 ** (attempt - 1))) + random.randint(3, 15)
                tqdm.write(f"HTTP {response.status_code} while downloading; waiting {wait}s")
                time.sleep(wait)
                continue
            response.raise_for_status()
            chunks = []
            total = int(response.headers.get("Content-Length", 0))
            with tqdm(total=total if total > 0 else None, desc=description[:52], unit="B", unit_scale=True, leave=False) as bar:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        chunks.append(chunk)
                        bar.update(len(chunk))
            return b"".join(chunks), response.headers.get("Content-Type", "")
        except requests.RequestException as error:
            if attempt == 5:
                raise
            wait = attempt * 5 + random.randint(0, 5)
            tqdm.write(f"Image error: {error}; waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("image request failed")


def valid_downloaded_rows(manifest_path: Path = MANIFEST_PATH, root: Path = ROOT) -> list[dict[str, str]]:
    if not manifest_path.exists():
        return []
    latest = {}
    with manifest_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row.get("image_id"):
                latest[row["image_id"]] = row

    valid = []
    for row in latest.values():
        if row.get("download_status") != "downloaded" or not row.get("local_path"):
            continue
        path = Path(row["local_path"])
        path = path if path.is_absolute() else root / path
        try:
            with Image.open(path) as image:
                image.verify()
        except (OSError, UnidentifiedImageError):
            continue
        valid.append(row)
    return valid


def taxon_count_key(label: str, requested_species: str) -> tuple[str, str]:
    return label, normalize_name(requested_species)


def taxon_target(spec: TaxonSpec, per_class: int) -> int:
    matching = [candidate for candidate in TARGET_TAXA if candidate.label == spec.label]
    position = matching.index(spec)
    base, remainder = divmod(per_class, len(matching))
    return base + (position < remainder)


def read_existing() -> tuple[set[str], set[str], dict[tuple[str, str], int]]:
    ids = set()
    hashes = set()
    inat_counts = {taxon_count_key(spec.label, spec.name): 0 for spec in TARGET_TAXA}
    for row in valid_downloaded_rows():
        ids.add(row["image_id"])
        if row.get("sha256"):
            hashes.add(row["sha256"])
        key = taxon_count_key(row.get("target_label", ""), row.get("requested_species", ""))
        if row.get("source") == "inaturalist" and key in inat_counts:
            inat_counts[key] += 1
    return ids, hashes, inat_counts


def append_manifest(row: dict[str, Any]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = MANIFEST_PATH.exists()
    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in MANIFEST_COLUMNS})


def exact_taxon_match(taxon: dict[str, Any], spec: TaxonSpec) -> bool:
    return normalize_name(taxon.get("name") or "") == normalize_name(spec.name) and taxon.get("rank") == spec.rank


def resolve_taxon(spec: TaxonSpec) -> dict[str, Any]:
    if spec.taxon_id is not None:
        payload = request_json(f"{INAT_API}/taxa/{spec.taxon_id}")
        results = payload.get("results", [])
        if not results:
            raise RuntimeError(f"taxon id not found for {spec.label}: {spec.taxon_id}")
        taxon = results[0]
        if not exact_taxon_match(taxon, spec):
            raise RuntimeError(
                f"taxon id mismatch for {spec.label}: expected {spec.name}:{spec.rank}, "
                f"got {taxon.get('name')}:{taxon.get('rank')}"
            )
        return taxon

    candidates = []
    for endpoint in ["taxa", "taxa/autocomplete"]:
        payload = request_json(f"{INAT_API}/{endpoint}", {"q": spec.name, "per_page": 50})
        candidates.extend(payload.get("results", []))
    exact = [taxon for taxon in candidates if exact_taxon_match(taxon, spec)]
    active = [taxon for taxon in exact if taxon.get("is_active", True)]
    if active:
        return active[0]
    if exact:
        return exact[0]
    names = ", ".join(f"{taxon.get('name')}:{taxon.get('rank')}" for taxon in candidates[:8])
    raise RuntimeError(f"no exact iNaturalist taxon for {spec.label}={spec.name} rank={spec.rank}; candidates={names}")


def taxon_matches_observation(taxon: dict[str, Any], taxon_id: int, spec: TaxonSpec) -> bool:
    returned_name = taxon.get("name") or ""
    if spec.rank in {"species", "hybrid"}:
        return normalize_name(returned_name) == normalize_name(spec.name)
    ancestor_ids = set(taxon.get("ancestor_ids") or [])
    return taxon.get("id") == taxon_id or taxon_id in ancestor_ids


def inat_large_url(url: str) -> str:
    return (
        url.replace("/square.", "/large.")
        .replace("/medium.", "/large.")
        .replace("square.jpg", "large.jpg")
        .replace("medium.jpg", "large.jpg")
        .replace("square.jpeg", "large.jpeg")
        .replace("medium.jpeg", "large.jpeg")
    )


def validate_image(image_bytes: bytes, min_blur_score: float) -> tuple[int, int, float]:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size
            rgb = np.array(image.convert("RGB"))
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"decode_failed:{type(error).__name__}") from error
    if width < MIN_WIDTH or height < MIN_HEIGHT:
        raise ValueError(f"too_small:{width}x{height}")
    blur_score = float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
    if blur_score < min_blur_score:
        raise ValueError(f"too_blurry:{blur_score:.2f}")
    return width, height, blur_score


def extension(content_type: str, image_url: str) -> str:
    text = (content_type or "").lower()
    if "jpeg" in text or "jpg" in text:
        return ".jpg"
    if "png" in text:
        return ".png"
    if "webp" in text:
        return ".webp"
    guessed, _ = mimetypes.guess_type(image_url)
    if guessed and "png" in guessed:
        return ".png"
    if guessed and "webp" in guessed:
        return ".webp"
    return ".jpg"


def save_image(image_bytes: bytes, label: str, image_id: str, content_type: str, image_url: str) -> Path:
    output_dir = DATASET_ROOT / label / "inaturalist"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{image_id}{extension(content_type, image_url)}"
    path.write_bytes(image_bytes)
    return path


def observation_params(taxon_id: int, quality_grade: str, phenology: list[str]) -> dict[str, Any]:
    params = {
        "taxon_id": taxon_id,
        "quality_grade": quality_grade,
        "photos": "true",
        "photo_license": ",".join(sorted(ALLOWED_LICENSES)),
    }
    if phenology:
        params.update(
            {
                "term_id": 12,
                "term_value_id": ",".join(str(PHENOLOGY_VALUES[value]) for value in phenology),
            }
        )
    return params


def observation_total(taxon_id: int, quality_grade: str, phenology: list[str]) -> int:
    params = observation_params(taxon_id, quality_grade, phenology)
    params["per_page"] = 1
    payload = request_json(
        f"{INAT_API}/observations",
        params,
    )
    return int(payload.get("total_results") or 0)


def collect_taxon(
    spec: TaxonSpec,
    taxon: dict[str, Any],
    quality_totals: dict[str, int],
    args,
    ids: set[str],
    hashes: set[str],
    counts: dict[tuple[str, str], int],
    target: int,
) -> int:
    accepted = 0
    taxon_id = int(taxon["id"])
    count_key = taxon_count_key(spec.label, spec.name)
    remaining = max(0, target - counts[count_key])
    available = sum(quality_totals.get(grade, 0) for grade in args.quality_grades)
    progress = tqdm(total=min(remaining, available), desc=f"{spec.label}/{spec.name} downloads", unit="img", dynamic_ncols=True)

    for quality_grade in args.quality_grades:
        page = 1
        while counts[count_key] < target:
            params = observation_params(taxon_id, quality_grade, args.phenology)
            params.update(
                {
                    "per_page": PER_PAGE,
                    "page": page,
                    "order_by": "observed_on",
                    "order": "desc",
                }
            )
            payload = request_json(
                f"{INAT_API}/observations",
                params,
            )
            observations = payload.get("results", [])
            if not observations:
                break
            for observation in observations:
                if counts[count_key] >= target:
                    break
                observation_taxon = observation.get("taxon") or {}
                if not taxon_matches_observation(observation_taxon, taxon_id, spec):
                    continue
                for photo in allowed_photos(observation):
                    if counts[count_key] >= target:
                        break
                    observation_id = observation.get("id")
                    photo_id = photo.get("id")
                    if not observation_id or not photo_id:
                        continue
                    image_id = f"inat_{observation_id}_{photo_id}"
                    if image_id in ids:
                        continue
                    photo_license = normalize_license(photo.get("license_code"))
                    photo_url = photo.get("url")
                    row = {
                        "image_id": image_id,
                        "target_label": spec.label,
                        "source": "inaturalist",
                        "requested_species": spec.name,
                        "returned_species": observation_taxon.get("name", ""),
                        "source_record_id": observation_id,
                        "photo_or_media_id": photo_id,
                        "source_url": observation.get("uri"),
                        "image_url": "",
                        "photo_license": photo_license,
                        "attribution": photo.get("attribution"),
                        "country": "",
                        "place_guess": observation.get("place_guess"),
                        "download_status": "rejected",
                    }
                    if not photo_url:
                        row["rejection_reason"] = "missing_photo_url"
                        if args.record_rejections:
                            append_manifest(row)
                        continue
                    if not is_allowed_license(photo_license):
                        row["rejection_reason"] = f"unsupported_license:{photo_license or 'missing'}"
                        if args.record_rejections:
                            append_manifest(row)
                        continue
                    image_url = inat_large_url(photo_url)
                    row["image_url"] = image_url
                    try:
                        image_bytes, content_type = request_image(
                            image_url,
                            f"{spec.label}/{spec.name} {counts[count_key] + 1}/{target} {quality_grade}",
                        )
                        width, height, _blur_score = validate_image(image_bytes, args.min_blur_score)
                        digest = hashlib.sha256(image_bytes).hexdigest()
                        if digest in hashes:
                            row["rejection_reason"] = "duplicate_sha256"
                            if args.record_rejections:
                                append_manifest(row)
                            continue
                        path = save_image(image_bytes, spec.label, image_id, content_type, image_url)
                        row.update(
                            {
                                "width": width,
                                "height": height,
                                "file_size_bytes": len(image_bytes),
                                "sha256": digest,
                                "local_path": path.relative_to(ROOT).as_posix(),
                                "download_status": "downloaded",
                                "rejection_reason": "",
                            }
                        )
                        append_manifest(row)
                        ids.add(image_id)
                        hashes.add(digest)
                        counts[count_key] += 1
                        accepted += 1
                        progress.update(1)
                    except (ValueError, requests.RequestException) as error:
                        row["rejection_reason"] = f"{type(error).__name__}:{error}"
                        if args.record_rejections:
                            append_manifest(row)
            page += 1
    progress.close()
    return accepted


def selected_specs(labels: set[str] | None) -> list[TaxonSpec]:
    specs = TARGET_TAXA
    if labels:
        specs = [spec for spec in specs if spec.label in labels]
    return specs


def write_taxa_report(rows: list[dict[str, Any]]) -> None:
    TAXA_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with TAXA_REPORT.open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["label", "requested_name", "requested_rank", "taxon_id", "resolved_name", "resolved_rank", "is_active", "quality_totals"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--add-per-class", type=int, help="add this many new images per class")
    parser.add_argument("--labels", nargs="*", help="optional subset of target labels")
    parser.add_argument("--quality-grades", nargs="+", default=DEFAULT_QUALITY_GRADES)
    parser.add_argument("--phenology", nargs="+", choices=sorted(PHENOLOGY_VALUES), default=[])
    parser.add_argument("--min-blur-score", type=float, default=MIN_BLUR_SCORE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record-rejections", action="store_true")
    args = parser.parse_args()
    if args.add_per_class is not None and args.add_per_class <= 0:
        parser.error("--add-per-class must be greater than zero")

    labels = set(args.labels or [])
    specs = selected_specs(labels if labels else None)
    if labels and not specs:
        raise SystemExit(f"no matching labels: {sorted(labels)}")

    taxa_rows = []
    resolved = []
    for spec in specs:
        taxon = resolve_taxon(spec)
        quality_totals = {
            grade: observation_total(int(taxon["id"]), grade, args.phenology)
            for grade in args.quality_grades
        }
        taxa_rows.append(
            {
                "label": spec.label,
                "requested_name": spec.name,
                "requested_rank": spec.rank,
                "taxon_id": taxon["id"],
                "resolved_name": taxon.get("name", ""),
                "resolved_rank": taxon.get("rank", ""),
                "is_active": taxon.get("is_active", ""),
                "quality_totals": ";".join(f"{grade}:{total}" for grade, total in quality_totals.items()),
            }
        )
        resolved.append((spec, taxon, quality_totals))
        print(f"{spec.label}: {spec.name} -> taxon_id={taxon['id']} totals={quality_totals}")

    write_taxa_report(taxa_rows)
    if args.dry_run:
        print(f"wrote {TAXA_REPORT}")
        return

    ids, hashes, counts = read_existing()
    for spec, taxon, quality_totals in resolved:
        count_key = taxon_count_key(spec.label, spec.name)
        if args.add_per_class is not None:
            target = counts[count_key] + taxon_target(spec, args.add_per_class)
        else:
            target = taxon_target(spec, args.per_class)
        if counts[count_key] >= target:
            print(f"{spec.label}/{spec.name}: already has {counts[count_key]} iNaturalist images (target={target})")
            continue
        added = collect_taxon(spec, taxon, quality_totals, args, ids, hashes, counts, target)
        print(f"{spec.label}/{spec.name}: downloaded {added}; taxon total now {counts[count_key]}/{target}")

    print(f"manifest: {MANIFEST_PATH}")
    print("next: .venv/bin/python src/data/01_enrich_metadata.py")
    print("next: .venv/bin/python src/data/02_deduplicate.py")
    print("next: .venv/bin/python src/data/03_split_dataset.py")


if __name__ == "__main__":
    main()
