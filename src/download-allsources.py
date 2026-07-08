from __future__ import annotations

import csv
import hashlib
import mimetypes
import time
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Iterator

import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm



INAT_API = "https://api.inaturalist.org/v1"
GBIF_API = "https://api.gbif.org/v1"

DATASET_ROOT = Path("dataset")
METADATA_ROOT = Path("metadata")
MANIFEST_PATH = METADATA_ROOT / "combined_manifest.csv"

# 0 means unlimited.
# For the first test, set this to 20 or 50.
MAX_ACCEPTED_PER_SOURCE_SPECIES = 0

# 0 means use every photo attached to an accepted iNaturalist observation.
MAX_PHOTOS_PER_INAT_OBSERVATION = 0

INAT_PER_PAGE = 200
GBIF_PER_PAGE = 300

MIN_WIDTH = 320
MIN_HEIGHT = 320

API_DELAY_SECONDS = 0.5
IMAGE_DELAY_SECONDS = 0.1

# Keep only reusable licenses.
# NC and ND images are skipped.
ALLOWED_LICENSES = {
    "cc0",
    "cc-by",
    "cc-by-sa",
}

HEADERS = {
    "User-Agent": "tunisia-plant-classification-dataset/1.0"
}

# Final class folder -> exact source species.
TARGETS: dict[str, list[str]] = {
    "olive": [
        "Olea europaea",
    ],
    "tomato": [
        "Solanum lycopersicum",
    ],
    "potato": [
        "Solanum tuberosum",
    ],
    "pepper": [
        "Capsicum annuum",
        "Capsicum frutescens",
        "Capsicum chinense",
    ],
    "wheat": [
        "Triticum aestivum",
        "Triticum durum",
    ],
    "fig": [
        "Ficus carica",
    ],
    "grapevine": [
        "Vitis vinifera",
    ],
    "orange": [
        "Citrus sinensis",
    ],
    "lemon": [
        "Citrus limon",
    ],
    "mandarin_clementine": [
        "Citrus reticulata",
        "Citrus clementina",
    ],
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



def ensure_project_files() -> None:
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    METADATA_ROOT.mkdir(parents=True, exist_ok=True)

    for label in TARGETS:
        (DATASET_ROOT / label / "inaturalist").mkdir(parents=True, exist_ok=True)
        (DATASET_ROOT / label / "gbif").mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()


def append_manifest(row: dict[str, Any]) -> None:
    clean_row = {
        column: row.get(column, "")
        for column in MANIFEST_COLUMNS
    }

    with MANIFEST_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=MANIFEST_COLUMNS)
        writer.writerow(clean_row)


def load_existing_state() -> tuple[set[str], set[str]]:
    """
    Returns:
    - already downloaded image IDs
    - SHA-256 hashes already downloaded

    This allows the script to resume safely.
    """
    downloaded_ids: set[str] = set()
    downloaded_hashes: set[str] = set()

    if not MANIFEST_PATH.exists():
        return downloaded_ids, downloaded_hashes

    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("download_status") != "downloaded":
                continue

            image_id = row.get("image_id")
            sha256 = row.get("sha256")

            if image_id:
                downloaded_ids.add(image_id)

            if sha256:
                downloaded_hashes.add(sha256)

    return downloaded_ids, downloaded_hashes



def request_json(
    url: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    for attempt in range(1, 4):
        try:
            response = requests.get(
                url,
                params=params,
                headers=HEADERS,
                timeout=45,
            )
            response.raise_for_status()
            return response.json()

        except requests.RequestException as error:
            tqdm.write(
                f"API request failed ({attempt}/3): {error}"
            )

            if attempt == 3:
                raise

            time.sleep(attempt * 2)

    raise RuntimeError("Unexpected request failure")


def request_image_with_progress(
    url: str,
    description: str,
) -> tuple[bytes, str]:
    """
    Streams one file and displays:
    - downloaded file size
    - total file size when known
    - current download speed
    """

    for attempt in range(1, 4):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=60,
                stream=True,
            )
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            total_size = int(response.headers.get("Content-Length", 0))

            chunks: list[bytes] = []

            with tqdm(
                total=total_size if total_size > 0 else None,
                desc=description[:48],
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                leave=False,
                dynamic_ncols=True,
            ) as progress:
                for chunk in response.iter_content(chunk_size=64 * 1024):
                    if not chunk:
                        continue

                    chunks.append(chunk)
                    progress.update(len(chunk))

            return b"".join(chunks), content_type

        except requests.RequestException as error:
            tqdm.write(
                f"Image download failed ({attempt}/3): {error}"
            )

            if attempt == 3:
                raise

            time.sleep(attempt * 2)

    raise RuntimeError("Unexpected image download failure")



def normalize_license(value: str | None) -> str | None:
    if not value:
        return None

    normalized = value.strip().lower()

    # iNaturalist style license codes.
    normalized = normalized.replace("_", "-")
    normalized = normalized.replace(" ", "-")

    # GBIF / Creative Commons URLs.
    if "creativecommons.org/publicdomain/zero" in normalized:
        return "cc0"

    if "creativecommons.org/licenses/by-sa" in normalized:
        return "cc-by-sa"

    if "creativecommons.org/licenses/by" in normalized:
        return "cc-by"

    # Common code cleanup.
    if normalized.startswith("cc0"):
        return "cc0"

    if normalized.startswith("cc-by-sa"):
        return "cc-by-sa"

    if normalized.startswith("cc-by"):
        return "cc-by"

    return normalized


def is_allowed_license(value: str | None) -> bool:
    normalized = normalize_license(value)

    if not normalized:
        return False

    if normalized in ALLOWED_LICENSES:
        return True

    # Explicitly reject non-commercial / no-derivatives.
    if "-nc" in normalized or "-nd" in normalized:
        return False

    return normalized.startswith("cc-by")



def validate_image(image_bytes: bytes) -> tuple[int, int]:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        with Image.open(BytesIO(image_bytes)) as image:
            width, height = image.size

    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(
            f"decode_failed:{type(error).__name__}"
        ) from error

    if width < MIN_WIDTH or height < MIN_HEIGHT:
        raise ValueError(
            f"too_small:{width}x{height}"
        )

    return width, height


def extension_from_content_type(
    content_type: str | None,
    image_url: str,
) -> str:
    if content_type:
        content_type = content_type.lower()

        if "jpeg" in content_type or "jpg" in content_type:
            return ".jpg"

        if "png" in content_type:
            return ".png"

        if "webp" in content_type:
            return ".webp"

    guessed, _ = mimetypes.guess_type(image_url)

    if guessed:
        if "png" in guessed:
            return ".png"

        if "webp" in guessed:
            return ".webp"

    return ".jpg"


def save_image(
    image_bytes: bytes,
    output_dir: Path,
    image_id: str,
    content_type: str,
    image_url: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = extension_from_content_type(
        content_type,
        image_url,
    )

    image_path = output_dir / f"{image_id}{suffix}"
    image_path.write_bytes(image_bytes)

    return image_path



def resolve_inat_taxon(species: str) -> int:
    payload = request_json(
        f"{INAT_API}/taxa",
        {
            "q": species,
            "rank": "species",
            "per_page": 30,
        },
    )

    for taxon in payload.get("results", []):
        if taxon.get("name") == species:
            taxon_id = taxon.get("id")

            if taxon_id:
                return int(taxon_id)

    raise RuntimeError(
        f"Could not resolve exact iNaturalist taxon: {species}"
    )


def inat_large_url(url: str) -> str:
    """
    iNaturalist usually returns a square preview URL.
    Convert it to the larger version.
    """
    return (
        url.replace("/square.", "/large.")
        .replace("/medium.", "/large.")
        .replace("square.jpg", "large.jpg")
        .replace("medium.jpg", "large.jpg")
        .replace("square.jpeg", "large.jpeg")
        .replace("medium.jpeg", "large.jpeg")
    )


def collect_inaturalist_species(
    label: str,
    species: str,
    downloaded_ids: set[str],
    downloaded_hashes: set[str],
    total_progress: tqdm,
) -> int:
    accepted = 0
    page = 1

    output_dir = DATASET_ROOT / label / "inaturalist"

    taxon_id = resolve_inat_taxon(species)

    tqdm.write(
        f"\n[iNaturalist] {species} "
        f"-> taxon_id={taxon_id}"
    )

    while True:
        if (
            MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
            and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
        ):
            break

        payload = request_json(
            f"{INAT_API}/observations",
            {
                "taxon_id": taxon_id,
                "quality_grade": "research",
                "photos": "true",
                "per_page": INAT_PER_PAGE,
                "page": page,
                "order_by": "observed_on",
                "order": "desc",
            },
        )

        observations = payload.get("results", [])

        if not observations:
            break

        tqdm.write(
            f"[iNaturalist] {species}: "
            f"page={page}, observations={len(observations)}"
        )

        for observation in observations:
            if (
                MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
                and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
            ):
                break

            taxon = observation.get("taxon") or {}
            returned_species = taxon.get("name")

            if returned_species != species:
                continue

            observation_id = observation.get("id")
            photos = observation.get("photos") or []

            if MAX_PHOTOS_PER_INAT_OBSERVATION > 0:
                photos = photos[:MAX_PHOTOS_PER_INAT_OBSERVATION]

            for photo in photos:
                if (
                    MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
                    and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
                ):
                    break

                photo_id = photo.get("id")

                if not observation_id or not photo_id:
                    continue

                image_id = f"inat_{observation_id}_{photo_id}"

                if image_id in downloaded_ids:
                    continue

                photo_url = photo.get("url")
                photo_license = normalize_license(
                    photo.get("license_code")
                )

                row = {
                    "image_id": image_id,
                    "target_label": label,
                    "source": "inaturalist",
                    "requested_species": species,
                    "returned_species": returned_species,
                    "source_record_id": observation_id,
                    "photo_or_media_id": photo_id,
                    "source_url": observation.get("uri"),
                    "image_url": "",
                    "photo_license": photo_license,
                    "attribution": photo.get("attribution"),
                    "country": "",
                    "place_guess": observation.get("place_guess"),
                    "width": "",
                    "height": "",
                    "file_size_bytes": "",
                    "sha256": "",
                    "local_path": "",
                    "download_status": "rejected",
                    "rejection_reason": "",
                }

                if not photo_url:
                    row["rejection_reason"] = "missing_photo_url"
                    append_manifest(row)
                    continue

                if not is_allowed_license(photo_license):
                    row["rejection_reason"] = (
                        f"unsupported_license:"
                        f"{photo_license or 'missing'}"
                    )
                    append_manifest(row)
                    continue

                image_url = inat_large_url(photo_url)
                row["image_url"] = image_url

                try:
                    image_bytes, content_type = (
                        request_image_with_progress(
                            image_url,
                            f"iNat {label} #{accepted + 1}",
                        )
                    )

                    width, height = validate_image(image_bytes)
                    sha256 = hashlib.sha256(image_bytes).hexdigest()

                    if sha256 in downloaded_hashes:
                        row["rejection_reason"] = "duplicate_sha256"
                        append_manifest(row)
                        continue

                    image_path = save_image(
                        image_bytes=image_bytes,
                        output_dir=output_dir,
                        image_id=image_id,
                        content_type=content_type,
                        image_url=image_url,
                    )

                    row["width"] = width
                    row["height"] = height
                    row["file_size_bytes"] = len(image_bytes)
                    row["sha256"] = sha256
                    row["local_path"] = str(image_path)
                    row["download_status"] = "downloaded"

                    append_manifest(row)

                    downloaded_ids.add(image_id)
                    downloaded_hashes.add(sha256)

                    accepted += 1
                    total_progress.update(1)

                    tqdm.write(
                        f"[iNat] {label}: {accepted} accepted | "
                        f"{width}x{height} | "
                        f"{len(image_bytes) / 1024 / 1024:.2f} MB"
                    )

                except ValueError as error:
                    row["rejection_reason"] = str(error)
                    append_manifest(row)

                except requests.RequestException as error:
                    row["rejection_reason"] = (
                        f"download_failed:{type(error).__name__}"
                    )
                    append_manifest(row)

                time.sleep(IMAGE_DELAY_SECONDS)

        page += 1
        time.sleep(API_DELAY_SECONDS)

    return accepted



def resolve_gbif_taxon_key(species: str) -> int:
    payload = request_json(
        f"{GBIF_API}/species/match",
        {
            "name": species,
            "rank": "species",
        },
    )

    usage_key = payload.get("usageKey")
    canonical_name = payload.get("canonicalName")
    match_type = payload.get("matchType")

    if (
        not usage_key
        or canonical_name != species
        or match_type != "EXACT"
    ):
        raise RuntimeError(
            f"Could not safely resolve exact GBIF taxon "
            f"for {species}: {payload}"
        )

    return int(usage_key)


def extension_value(
    item: dict[str, Any],
    suffix: str,
) -> str | None:
    for key, value in item.items():
        if key.endswith(suffix):
            return str(value) if value is not None else None

    return None


def extract_gbif_media(
    record: dict[str, Any],
) -> Iterator[dict[str, Any]]:
    """
    Supports both standard GBIF media and extension-style
    multimedia records.
    """

    for media in record.get("media", []) or []:
        yield {
            "identifier": media.get("identifier"),
            "license": media.get("license"),
            "creator": media.get("creator"),
            "rights_holder": media.get("rightsHolder"),
            "references": media.get("references"),
        }

    extensions = record.get("extensions", {}) or {}

    if isinstance(extensions, dict):
        groups = extensions.values()
    else:
        groups = extensions

    for group in groups:
        if not isinstance(group, list):
            continue

        for item in group:
            if not isinstance(item, dict):
                continue

            media_type = extension_value(item, "/type")

            if (
                media_type
                and "stillimage" not in media_type.lower()
            ):
                continue

            yield {
                "identifier": extension_value(item, "/identifier"),
                "license": extension_value(item, "/license"),
                "creator": extension_value(item, "/creator"),
                "rights_holder": extension_value(
                    item,
                    "/rightsHolder",
                ),
                "references": extension_value(item, "/references"),
            }


def collect_gbif_species(
    label: str,
    species: str,
    downloaded_ids: set[str],
    downloaded_hashes: set[str],
    total_progress: tqdm,
) -> int:
    accepted = 0
    offset = 0

    output_dir = DATASET_ROOT / label / "gbif"
    taxon_key = resolve_gbif_taxon_key(species)

    tqdm.write(
        f"\n[GBIF] {species} -> taxonKey={taxon_key}"
    )

    while True:
        if (
            MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
            and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
        ):
            break

        payload = request_json(
            f"{GBIF_API}/occurrence/search",
            {
                "taxonKey": taxon_key,
                "mediaType": "StillImage",
                "limit": GBIF_PER_PAGE,
                "offset": offset,
            },
        )

        records = payload.get("results", [])

        if not records:
            break

        tqdm.write(
            f"[GBIF] {species}: "
            f"offset={offset}, records={len(records)}"
        )

        for record in records:
            if (
                MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
                and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
            ):
                break

            returned_species = (
                record.get("species")
                or record.get("scientificName")
                or ""
            )

            if species.lower() not in returned_species.lower():
                continue

            occurrence_key = record.get("key")

            for media_index, media in enumerate(
                extract_gbif_media(record)
            ):
                if (
                    MAX_ACCEPTED_PER_SOURCE_SPECIES > 0
                    and accepted >= MAX_ACCEPTED_PER_SOURCE_SPECIES
                ):
                    break

                image_id = f"gbif_{occurrence_key}_{media_index}"

                if image_id in downloaded_ids:
                    continue

                image_url = media.get("identifier")
                media_license = normalize_license(
                    media.get("license")
                )

                row = {
                    "image_id": image_id,
                    "target_label": label,
                    "source": "gbif",
                    "requested_species": species,
                    "returned_species": returned_species,
                    "source_record_id": occurrence_key,
                    "photo_or_media_id": media_index,
                    "source_url": (
                        f"https://www.gbif.org/occurrence/"
                        f"{occurrence_key}"
                    ),
                    "image_url": image_url,
                    "photo_license": media_license,
                    "attribution": (
                        media.get("creator")
                        or media.get("rights_holder")
                    ),
                    "country": record.get("country"),
                    "place_guess": "",
                    "width": "",
                    "height": "",
                    "file_size_bytes": "",
                    "sha256": "",
                    "local_path": "",
                    "download_status": "rejected",
                    "rejection_reason": "",
                }

                if not image_url:
                    row["rejection_reason"] = (
                        "missing_media_identifier"
                    )
                    append_manifest(row)
                    continue

                if not is_allowed_license(media_license):
                    row["rejection_reason"] = (
                        f"unsupported_license:"
                        f"{media_license or 'missing'}"
                    )
                    append_manifest(row)
                    continue

                try:
                    image_bytes, content_type = (
                        request_image_with_progress(
                            image_url,
                            f"GBIF {label} #{accepted + 1}",
                        )
                    )

                    width, height = validate_image(image_bytes)
                    sha256 = hashlib.sha256(image_bytes).hexdigest()

                    if sha256 in downloaded_hashes:
                        row["rejection_reason"] = "duplicate_sha256"
                        append_manifest(row)
                        continue

                    image_path = save_image(
                        image_bytes=image_bytes,
                        output_dir=output_dir,
                        image_id=image_id,
                        content_type=content_type,
                        image_url=image_url,
                    )

                    row["width"] = width
                    row["height"] = height
                    row["file_size_bytes"] = len(image_bytes)
                    row["sha256"] = sha256
                    row["local_path"] = str(image_path)
                    row["download_status"] = "downloaded"

                    append_manifest(row)

                    downloaded_ids.add(image_id)
                    downloaded_hashes.add(sha256)

                    accepted += 1
                    total_progress.update(1)

                    tqdm.write(
                        f"[GBIF] {label}: {accepted} accepted | "
                        f"{width}x{height} | "
                        f"{len(image_bytes) / 1024 / 1024:.2f} MB"
                    )

                except ValueError as error:
                    row["rejection_reason"] = str(error)
                    append_manifest(row)

                except requests.RequestException as error:
                    row["rejection_reason"] = (
                        f"download_failed:{type(error).__name__}"
                    )
                    append_manifest(row)

                time.sleep(IMAGE_DELAY_SECONDS)

        if payload.get("endOfRecords", False):
            break

        offset += GBIF_PER_PAGE
        time.sleep(API_DELAY_SECONDS)

    return accepted



def print_class_counts() -> None:
    counts: dict[str, dict[str, int]] = {
        label: {
            "inaturalist": 0,
            "gbif": 0,
            "total": 0,
        }
        for label in TARGETS
    }

    if not MANIFEST_PATH.exists():
        return

    with MANIFEST_PATH.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            if row.get("download_status") != "downloaded":
                continue

            label = row.get("target_label")
            source = row.get("source")

            if label not in counts:
                continue

            if source not in {"inaturalist", "gbif"}:
                continue

            counts[label][source] += 1
            counts[label]["total"] += 1

    print("\n" + "=" * 62)
    print("ACCEPTED IMAGE COUNTS")
    print("=" * 62)
    print(
        f"{'CLASS':<24} "
        f"{'iNaturalist':>13} "
        f"{'GBIF':>10} "
        f"{'TOTAL':>10}"
    )
    print("-" * 62)

    overall_inat = 0
    overall_gbif = 0
    overall_total = 0

    for label, values in counts.items():
        print(
            f"{label:<24} "
            f"{values['inaturalist']:>13} "
            f"{values['gbif']:>10} "
            f"{values['total']:>10}"
        )

        overall_inat += values["inaturalist"]
        overall_gbif += values["gbif"]
        overall_total += values["total"]

    print("-" * 62)
    print(
        f"{'TOTAL':<24} "
        f"{overall_inat:>13} "
        f"{overall_gbif:>10} "
        f"{overall_total:>10}"
    )
    print("=" * 62)


def print_disk_usage() -> None:
    total_bytes = 0

    for path in DATASET_ROOT.rglob("*"):
        if path.is_file():
            total_bytes += path.stat().st_size

    print(
        f"Dataset disk usage: "
        f"{total_bytes / 1024 / 1024 / 1024:.2f} GB"
    )


def main() -> None:
    ensure_project_files()

    downloaded_ids, downloaded_hashes = load_existing_state()

    print("=" * 70)
    print("Combined iNaturalist + GBIF dataset collector")
    print(f"Existing accepted images: {len(downloaded_ids)}")

    if MAX_ACCEPTED_PER_SOURCE_SPECIES == 0:
        print("Per source/species image cap: UNLIMITED")
    else:
        print(
            "Per source/species image cap: "
            f"{MAX_ACCEPTED_PER_SOURCE_SPECIES}"
        )

    print("=" * 70)

    total_progress = tqdm(
        desc="Accepted images",
        unit="img",
        dynamic_ncols=True,
    )

    try:
        for label, species_list in tqdm(
            TARGETS.items(),
            desc="Classes",
            unit="class",
            dynamic_ncols=True,
        ):
            for species in species_list:
                collect_inaturalist_species(
                    label=label,
                    species=species,
                    downloaded_ids=downloaded_ids,
                    downloaded_hashes=downloaded_hashes,
                    total_progress=total_progress,
                )

                collect_gbif_species(
                    label=label,
                    species=species,
                    downloaded_ids=downloaded_ids,
                    downloaded_hashes=downloaded_hashes,
                    total_progress=total_progress,
                )

    except KeyboardInterrupt:
        tqdm.write(
            "\nStopped safely. Run the same command again to resume."
        )

    finally:
        total_progress.close()

    print_class_counts()
    print_disk_usage()

    print(f"\nDataset root: {DATASET_ROOT.resolve()}")
    print(f"Manifest: {MANIFEST_PATH.resolve()}")


if __name__ == "__main__":
    main()