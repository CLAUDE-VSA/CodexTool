"""
Label Keywords
==============
Labels sentences with up to three binary columns:

  stats_label    — 1 if the sentence contains any statistical keyword
  topic_label    — 1 if the sentence contains any topic keyword  (requires --keywords_topic)
  combined_label — 1 if both stats_label and topic_label are 1   (requires --keywords_topic)

Alongside the labels, each row also records extra context:

  folder                — source directory the sentence came from
  stats_keywords_found  — the actual statistical keyword(s) that matched
  topic_keywords_found  — the actual topic keyword(s) that matched  (requires --keywords_topic)

A sentence matches a single-word keyword if any word in the sentence shares
the same Dutch word stem as the keyword (e.g. "indicatoren" matches keyword
"indicator"). This is word-boundary aware, so a keyword is not matched when it
only appears as a fragment inside a longer word with a different stem (e.g.
"waarde" does not match "voorwaarde"). Multi-word keyword phrases are matched
as a substring.

Output mirrors the input structure: for each <data_dir>/<subset>/*.jsonl the
labelled CSV is written to <data_dir>/<subset>_labeled/<file>.csv.

The dropped_tables.jsonl side file (budget tables / tables of contents that
prepare_data.py excluded) is labelled separately into
<subset>_labeled/dropped_tables.csv — same labelling and viewer pipeline as the
kept paragraphs, so the exclusions can be checked by eye. It keeps the `reason`
and `original_zin` columns and is left out of the normal sentence counts.

Usage:
    python label_keywords.py --data_dir data_loonkost --keywords_stats keywords_stats.txt
    python label_keywords.py --data_dir data_loonkost --keywords_stats keywords_stats.txt \\
                             --keywords_topic keywords_speedpedelec.txt
    python label_keywords.py --data_dir data_kw/foo --keywords_stats keywords_stats.txt \\
                             --keywords_topic keyword_files_cleaned/keywords_foo.txt \\
                             --output_dir data_kw/foo/labels

Pass --skip_existing to only label files whose output CSV does not yet exist
(skip the ones already labelled); by default every file is (re)labelled.
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Optional

from nltk.stem.snowball import DutchStemmer


FIELDNAMES_BASE = ["doc_id", "paragraph_number", "zin"]

_STEMMER = DutchStemmer()
_WORD_RE = re.compile(r"\w+", re.UNICODE)

# Minimum keyword length before it may match as the leading element of a
# compound. Short keywords (e.g. "som") are too noisy as prefixes, so they only
# match on the stem.
_MIN_COMPOUND_PREFIX = 4


def read_keywords(path: str) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]


def find_keywords(text: str, keywords: list[str]) -> list[str]:
    """Return the keywords from `keywords` that match `text`.

    A single-word keyword matches if any word in the text:
      * shares its Dutch stem (handles inflections, e.g. "waarde" ~ "waarden"),
        or
      * is a compound that has the keyword as its leading element, e.g. "loon"
        matches "loonkost" and "spreiding" matches "spreidingsmaat".

    Dutch compounds are head-final and the modifier comes first, so a keyword
    at the *start* of a longer word signals that word is about the keyword. A
    keyword that only appears as a trailing fragment is not matched, so
    "waarde" does not match "voorwaarde". A multi-word keyword matches as a
    substring. Order follows `keywords`; duplicates removed.
    """
    text_lower = text.lower()
    tokens = _WORD_RE.findall(text_lower)
    token_stems = {_STEMMER.stem(w) for w in tokens}
    found = []
    for kw in keywords:
        if " " in kw:
            # Multi-word phrases: substring match.
            if kw in text_lower:
                found.append(kw)
            continue
        if _STEMMER.stem(kw) in token_stems:
            found.append(kw)
            continue
        # Compound prefix: keyword is the leading element of a longer word
        # (e.g. "loonkost", "spreidingsmaat"), but never a trailing fragment
        # (e.g. "waarde" inside "voorwaarde").
        if len(kw) >= _MIN_COMPOUND_PREFIX and any(
            len(tok) > len(kw) and tok.startswith(kw) for tok in tokens
        ):
            found.append(kw)
    return found


def contains_keyword(text: str, keywords: list[str]) -> bool:
    return bool(find_keywords(text, keywords))


def label_file(
    jsonl_path: Path,
    out_path: Path,
    stats_keywords: list[str],
    topic_keywords: Optional[list[str]],
    folder: str,
    extra_fields: tuple[str, ...] = (),
) -> tuple[int, int, int, int]:
    """Label one JSONL file and write a CSV.

    Besides the binary labels, each row records the source `folder` and the
    actual matched keywords (`stats_keywords_found` / `topic_keywords_found`)
    so the match can be inspected rather than just seen as yes/no.

    `extra_fields` lists optional source columns to carry through to the CSV
    (e.g. `reason`, `original_zin` for the dropped-tables file). Records with
    no `zin` (the dropped-tables schema) fall back to a whitespace-collapsed
    `original_zin`, so the same labelling/visualisation pipeline applies.

    Returns (total, stats_positives, topic_positives, combined_positives).
    topic/combined counts are 0 when topic_keywords is None.
    """
    has_topic = topic_keywords is not None

    records = []
    has_sentence_number = False
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        # Dropped-tables records have no `zin`; fall back to the layout-
        # preserving `original_zin` collapsed onto a single line.
        zin = row.get("zin")
        if zin is None:
            zin = re.sub(r"\s+", " ", row.get("original_zin", "")).strip()

        stats_found = find_keywords(zin, stats_keywords)
        stats = 1 if stats_found else 0
        record = {
            "folder": folder,
            "doc_id": row["doc_id"],
            "paragraph_number": row["paragraph_number"],
            "zin": zin,
            "stats_label": stats,
            "stats_keywords_found": ", ".join(stats_found),
        }
        # Legacy sentence-level JSONL still carries a sentence_number; keep it
        # in the output CSV when present instead of dropping data silently.
        if "sentence_number" in row:
            record["sentence_number"] = row["sentence_number"]
            has_sentence_number = True
        if has_topic:
            topic_found = find_keywords(zin, topic_keywords)
            topic = 1 if topic_found else 0
            record["topic_label"] = topic
            record["topic_keywords_found"] = ", ".join(topic_found)
            record["combined_label"] = 1 if stats and topic else 0
        for fld in extra_fields:
            if fld in row:
                record[fld] = row[fld]
        records.append(record)

    fieldnames = ["folder", "doc_id", "paragraph_number"]
    if has_sentence_number:
        fieldnames.append("sentence_number")
    fieldnames += ["zin", "stats_label", "stats_keywords_found"]
    if has_topic:
        fieldnames += ["topic_label", "topic_keywords_found", "combined_label"]
    fieldnames += list(extra_fields)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    stats_pos = sum(r["stats_label"] for r in records)
    topic_pos = sum(r.get("topic_label", 0) for r in records)
    combined_pos = sum(r.get("combined_label", 0) for r in records)
    return len(records), stats_pos, topic_pos, combined_pos


def main():
    parser = argparse.ArgumentParser(description="Keyword-based sentence labeller")
    parser.add_argument("--data_dir", required=True,
                        help="Directory with train/val/test JSONL subsets")
    parser.add_argument("--keywords_stats", required=True,
                        help="File with statistical keywords (one per line)")
    parser.add_argument("--keywords_topic", default=None,
                        help="File with topic keywords (one per line); "
                             "enables topic_label and combined_label columns")
    parser.add_argument("--output_dir", default=None,
                        help="Root directory for labelled output. Each subset "
                             "gets its own subdirectory under here. Defaults to "
                             "{data_dir}/{subset}_labeled/ (legacy behaviour).")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Only label files whose output CSV does not yet "
                             "exist; skip the ones already labelled. By default "
                             "every file is (re)labelled.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    stats_keywords = read_keywords(args.keywords_stats)
    topic_keywords = read_keywords(args.keywords_topic) if args.keywords_topic else None

    print(f"Stats keywords  ({len(stats_keywords)}): {stats_keywords}")
    if topic_keywords is not None:
        print(f"Topic keywords  ({len(topic_keywords)}): {topic_keywords}")

    # Discover subsets: any subdirectory that contains .jsonl files.
    subsets = sorted(
        p.name for p in data_dir.iterdir()
        if p.is_dir() and any(p.glob("*.jsonl"))
    )
    if not subsets:
        print(f"No subset directories with .jsonl files found in {data_dir}")
        return

    for subset in subsets:
        subset_dir = data_dir / subset

        if args.output_dir is not None:
            out_dir = Path(args.output_dir) / subset
        else:
            out_dir = data_dir / f"{subset}_labeled"
        all_jsonl = sorted(subset_dir.glob("*.jsonl"))
        # Keep the dropped budget-table / TOC paragraphs apart from the kept
        # paragraphs: they have a different schema and shouldn't pollute the
        # normal counts, but we still label + emit them so they can be
        # visualised the same way (to verify the right rows were excluded).
        dropped_files = [p for p in all_jsonl if p.name == "dropped_tables.jsonl"]
        jsonl_files = [p for p in all_jsonl if p.name != "dropped_tables.jsonl"]

        total = stats_pos = topic_pos = combined_pos = 0
        skipped = 0
        for jsonl_path in jsonl_files:
            out_path = out_dir / jsonl_path.with_suffix(".csv").name
            if args.skip_existing and out_path.exists():
                skipped += 1
                continue
            n, s, t, c = label_file(
                jsonl_path, out_path, stats_keywords, topic_keywords,
                folder=str(subset_dir),
                # Carry the layout-preserving text through so the viewer can
                # show the original line/paragraph structure instead of the
                # whitespace-collapsed `zin`.
                extra_fields=("original_zin",),
            )
            total += n
            stats_pos += s
            topic_pos += t
            combined_pos += c

        pct = lambda k: f"{100 * k / total:.1f}%" if total else "—"
        msg = (f"  [{subset}] {total} sentences | "
               f"stats: {stats_pos} ({pct(stats_pos)})")
        if topic_keywords is not None:
            msg += (f" | topic: {topic_pos} ({pct(topic_pos)})"
                    f" | combined: {combined_pos} ({pct(combined_pos)})")
        if skipped:
            msg += f" | skipped {skipped} already-labelled file(s)"
        print(msg + f"  → {out_dir}/")

        for jsonl_path in dropped_files:
            out_path = out_dir / jsonl_path.with_suffix(".csv").name
            if args.skip_existing and out_path.exists():
                print(f"  [{subset}] dropped table/TOC paragraphs already "
                      f"labelled, skipping → {out_path}")
                continue
            n, s, t, c = label_file(
                jsonl_path, out_path, stats_keywords, topic_keywords,
                folder=str(subset_dir),
                extra_fields=("reason", "original_zin"),
            )
            print(f"  [{subset}] {n} dropped table/TOC paragraphs "
                  f"→ {out_path}")


if __name__ == "__main__":
    main()
