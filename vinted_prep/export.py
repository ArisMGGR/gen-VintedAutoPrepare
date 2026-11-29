"""Output folder layout, per item:

    <output root>/<item folder name>/
        01.jpg, 02.jpg, ...   processed photos, in the original order
        listing.txt           ready-to-paste text
        listing.json          everything, used to reopen an item later
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from vinted_prep.models import Item, Listing, PhotoResult, Status, folder_name

LISTING_JSON = "listing.json"
LISTING_TXT = "listing.txt"
_PHOTO_RE = re.compile(r"^\d{2,3}\.jpg$")


def photo_filename(index: int) -> str:
    return f"{index + 1:02d}.jpg"


def _read_listing_json(folder: Path) -> dict | None:
    """The folder's listing.json, or None if it is missing, unreadable or not a JSON object."""
    try:
        # From bytes, json detects UTF-8 (with or without BOM) and UTF-16/32, as Settings.load does.
        data = json.loads((folder / LISTING_JSON).read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _saved_source(folder: Path) -> str | None:
    data = _read_listing_json(folder)
    return data.get("source_dir") if data else None


def _same_source(saved, source: str) -> bool:
    """Compared as paths, as _is_output_folder does: on Windows 'Shirt' and 'shirt' are one folder."""
    return isinstance(saved, str) and bool(saved) and Path(saved) == Path(source)


def _belongs_to_other(candidate: Path, source: str) -> bool:
    if candidate.exists() and not candidate.is_dir():
        return True  # a file with the item's name: the folder can't be created there
    return candidate.exists() and any(candidate.iterdir()) and not _same_source(_saved_source(candidate), source)


def _saved_folder_for(root: Path, name: str, source: str, taken: set[Path] | frozenset[Path]) -> Path | None:
    """An existing '<name>' or '<name> (n)' folder whose listing.json names this source folder."""
    # IGNORECASE only widens the search; _same_source decides, as paths.
    pattern = re.compile(re.escape(name) + r"(?: \((\d+)\))?", re.IGNORECASE)
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    matches = sorted((int(m.group(1) or 1), p) for p in entries if (m := pattern.fullmatch(p.name)))
    for _, folder in matches:
        if folder not in taken and folder.is_dir() and _same_source(_saved_source(folder), source):
            return folder
    return None


def assign_output_dir(root: Path, source_dir: Path, taken: set[Path] | frozenset[Path] = frozenset()) -> Path:
    """<root>/<folder name>, or '<name> (2)' etc. if that belongs to a different source folder.
    A folder already holding this source's result is reused, even when a lower name is free.

    taken: folders already given to other items that may not have been written yet
    (two same-named folders added together must not share one output folder)."""
    source = str(source_dir.resolve())
    name = folder_name(source_dir)
    saved = _saved_folder_for(root, name, source, taken)
    if saved is not None:
        return saved
    candidate, n = root / name, 2
    while candidate in taken or _belongs_to_other(candidate, source):
        candidate = root / f"{name} ({n})"
        n += 1
    return candidate


def remove_stale_photos(output_dir: Path, keep: set[str]) -> None:
    if not output_dir.is_dir():
        return
    for p in output_dir.iterdir():
        if _PHOTO_RE.match(p.name) and p.name not in keep:
            p.unlink(missing_ok=True)


def listing_text(listing: Listing) -> str:
    rows = [
        ("Brand", listing.brand),
        ("Size", listing.size),
        ("Colour", listing.color),
        ("Material", listing.material),
    ]
    lines = ["TITLE", listing.title, "", "DESCRIPTION", listing.full_description(), ""]
    lines += [f"{label}: {value}" for label, value in rows if value]
    lines.append(f"Price: {listing.price:.2f} €")
    if listing.price_note:
        lines.append(f"({listing.price_note})")
    return "\n".join(lines) + "\n"


def save_item(item: Item) -> None:
    item.output_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "source_dir": str(item.source_dir.resolve()),
        "notes": item.notes,
        "photos": [
            {"source": str(p.source), "file": p.output.name if p.output else None, "uncropped": p.uncropped}
            for p in item.photos
        ],
        "listing": item.listing.to_dict() if item.listing else None,
    }
    (item.output_dir / LISTING_JSON).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    txt = item.output_dir / LISTING_TXT
    if item.listing:
        txt.write_text(listing_text(item.listing), encoding="utf-8")
    else:
        txt.unlink(missing_ok=True)


def load_saved(item: Item) -> bool:
    """Restore a previously processed item from its output folder. Returns True if found."""
    data = _read_listing_json(item.output_dir)
    if data is None:
        return False
    notes, photos = data.get("notes"), data.get("photos")
    item.notes = notes if isinstance(notes, str) else ""
    item.photos = []
    for p in photos if isinstance(photos, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("source"), str):
            continue  # hand-edited or damaged entry
        file = p.get("file")
        # Only our own NN.jpg names: a path here would let a photo toggle overwrite any file.
        out = item.output_dir / file if isinstance(file, str) and _PHOTO_RE.match(file) else None
        item.photos.append(
            PhotoResult(source=Path(p["source"]), output=out if out and out.exists() else None, uncropped=p.get("uncropped") is True)
        )
    listing = data.get("listing")
    item.listing = Listing.from_dict(listing) if isinstance(listing, dict) and listing else None
    has_photos = any(p.output for p in item.photos)
    item.status = Status.DONE if (item.listing and has_photos) else Status.PENDING
    item.message = "Loaded previous result" if item.status == Status.DONE else ""
    return True
