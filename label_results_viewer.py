"""
Visualiseer de resultaten van gelabelde CSV-bestanden (output van statistical_labelling_tool).

Usage:
    streamlit run label_results_viewer.py
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
""""

Het doel van deze app is om de resultaten van gelabelde CSV-bestanden te visualiseren en te analyseren. Het biedt functionaliteit voor het ontdekken van gelabelde bestanden, het laden van gegevens, het filteren en vergelijken van labels, en het weergeven van statistieken en grafieken. Gebruikers kunnen ook handmatig labels toevoegen en de voortgang bijhouden.
De app maakt gebruik van de python streamlit bibliotheek  om een interactieve interface te genereren.
"""






from label_keywords import _MIN_COMPOUND_PREFIX, _STEMMER, _WORD_RE

APP_DIR = Path(__file__).parent

_CODEX_DETAIL_URL = (
    "https://codex.opendata.api.vlaanderen.be:443/api/WetgevingDocument/{}"
)
_CODEX_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
}

# Label columns available as keyword-positive filter, in display order
KW_POS_COLS: list[tuple[str, str]] = [
    ("stats_label",    "Statistisch"),
    ("topic_label",    "Topic"),
    ("combined_label", "Gecombineerd"),
]

LABEL_COL = "statistische_informatie_label"
CONFIDENCE_COL = "confidence_statistische_informatie"
MODEL_COL = "model_name"
TIMESTAMP_COL = "gelabeld_op"
FORMULERING_COL = "statistische_formulering"
GT_LABEL_COL = "ground_truth_label"
GT_MATCH_COL = "ground_truth_match"
ERROR_TYPE_COL = "error_type"

SENTENCE_CANDIDATES = ["zin", "sentence", "text", "tekst", "content", "original_zin"]

# Recognized label columns in preferred display order.
# Binary (0/1) columns are normalized to "ja"/"nee" on load.
SELECTABLE_LABEL_COLS: list[tuple[str, str]] = [
    ("statistische_informatie_label", "Statistische informatie (LLM)"),
    ("stats_label",                   "Statistisch (keywords)"),
    ("topic_label",                   "Topic (keywords)"),
    ("combined_label",                "Gecombineerd (keywords)"),
    ("label",                         "Label"),
]
BINARY_LABEL_COLS = {"stats_label", "topic_label", "combined_label", "label"}

# Manual labelling output columns
OUT_STAT_COL  = "statistisch"
OUT_AGG_COL   = "geaggregeerd"
OUT_TOPIC_COL = "subthema"
OUT_LINK_COL  = "link_topic_statistiek"
OUT_TS_COL    = "gelabeld_op"
OUT_KEY_COL   = "_row_key"
MANUAL_LABEL_COLS = [OUT_STAT_COL, OUT_AGG_COL, OUT_TOPIC_COL, OUT_LINK_COL]


# ── File discovery ────────────────────────────────────────────────────────────


# Directories that never hold label CSVs but are huge — pruning them keeps the
# discovery walk fast (the venvs alone hold ~90k files) and avoids the periodic
# multi-second freezes caused by globbing the whole tree on every rerun.
_SKIP_DIRS = {
    "codex_venv", "bertenv", "venv", ".venv", "env",
    ".git", "__pycache__", "node_modules", ".ipynb_checkpoints",
}


@st.cache_data(show_spinner=False, ttl=30)
def discover_labeled_files() -> list[str]:
    """Find label CSVs, pruning large irrelevant dirs from the walk.

    Cached briefly (ttl) so repeated reruns don't re-walk the tree, while new
    files still show up within ~30s.
    """
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(APP_DIR):
        # Prune in-place so os.walk never descends into skipped dirs.
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        rel_dir = Path(dirpath).relative_to(APP_DIR)
        parts = rel_dir.parts
        in_labels = "labels" in parts
        in_split_dir = rel_dir.name in ("test_labeled", "train_labeled", "val_labeled")
        in_data_kw = parts == ("data_kw",)
        for fn in filenames:
            if not fn.endswith(".csv"):
                continue
            if not (fn.endswith("_gelabeld.csv") or in_labels
                    or in_split_dir or in_data_kw):
                continue
            full = Path(dirpath) / fn
            try:
                if full.stat().st_size == 0:
                    continue
            except OSError:
                continue
            found.add(str(full.relative_to(APP_DIR)))
    return sorted(found)


def filter_files_by_root(files: list[str], root: str) -> list[str]:
    if not root:
        return [f for f in files if "/" not in f]
    prefix = root.rstrip("/") + "/"
    return [f for f in files if f.startswith(prefix) and "/" not in f[len(prefix):]]


# ── Keyword matching & highlighting ────────────────────────────────────────


@st.cache_data(show_spinner=False)
def load_keyword_list(rel_path: str) -> list[str]:
    path = APP_DIR / rel_path
    if not path.exists():
        return []
    return [line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def infer_topic_from_path(rel_path: str) -> str | None:
    """For paths like data_kw/{topic}/labels/..., return {topic}."""
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "data_kw":
        return parts[1]
    return None


def find_keyword_spans(text: str, keywords: list[str]) -> list[tuple[int, int, str]]:
    """Find (start, end, keyword) spans in *text* matching *keywords*.

    Mirrors label_keywords.find_keywords (word-boundary aware): multi-word
    keywords match as a substring; single-word keywords match a whole word that
    shares the Dutch stem, or has the keyword as its leading element (compound
    prefix, e.g. "loon" in "loonkost"). A keyword is never matched as a mere
    trailing fragment, so "waarde" is not highlighted inside "voorwaarde".
    Spans may overlap.
    """
    if not keywords:
        return []
    text_lower = text.lower()
    spans: list[tuple[int, int, str]] = []

    # Multi-word phrases: substring match.
    for kw in keywords:
        if " " not in kw:
            continue
        start = 0
        while True:
            idx = text_lower.find(kw, start)
            if idx == -1:
                break
            spans.append((idx, idx + len(kw), kw))
            start = idx + 1

    # Single words: stem match, or compound-prefix match on whole tokens only.
    single_word_kw_stems = {kw: _STEMMER.stem(kw) for kw in keywords if " " not in kw}
    for m in _WORD_RE.finditer(text_lower):
        token = m.group()
        word_stem = _STEMMER.stem(token)
        for kw, stem in single_word_kw_stems.items():
            if stem == word_stem or (
                len(kw) >= _MIN_COMPOUND_PREFIX
                and len(token) > len(kw)
                and token.startswith(kw)
            ):
                spans.append((m.start(), m.end(), kw))

    return spans


def merge_spans(spans: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Resolve overlaps, preferring longer spans, for non-overlapping highlighting."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    merged: list[tuple[int, int, str]] = []
    last_end = -1
    for start, end, kw in ordered:
        if start >= last_end:
            merged.append((start, end, kw))
            last_end = end
    return merged


def highlight_text(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Wrap the given (non-overlapping) spans in <mark> tags."""
    if not spans:
        return text
    out = []
    pos = 0
    for start, end, _ in merge_spans(spans):
        out.append(text[pos:start])
        out.append(f'<mark style="background-color:#ffe066">{text[start:end]}</mark>')
        pos = end
    out.append(text[pos:])
    return "".join(out)


_DUTCH_MONTHS = {
    1: "januari", 2: "februari", 3: "maart", 4: "april", 5: "mei", 6: "juni",
    7: "juli", 8: "augustus", 9: "september", 10: "oktober", 11: "november",
    12: "december",
}


def _format_dutch_date(iso_str: str) -> str:
    try:
        d = datetime.fromisoformat(iso_str)
        return f"{d.day} {_DUTCH_MONTHS[d.month]} {d.year}"
    except Exception:
        return ""


@st.cache_data(show_spinner=False, ttl=24 * 3600)
def fetch_doc_title(doc_id: int) -> str:
    """Fetch the full official document title from the Codex API (cached per doc_id).

    The API's "Opschrift" field only holds the descriptive part (e.g.
    "houdende diverse bepalingen..."), not the full title, so it's combined
    with the document type and date (e.g. "Decreet van 30 juni 2017
    houdende diverse bepalingen...").

    A short timeout keeps a slow/unreachable API from freezing the app; on any
    failure we fall back to the numeric doc_id.
    """
    try:
        resp = requests.get(
            _CODEX_DETAIL_URL.format(doc_id),
            headers=_CODEX_HEADERS,
            timeout=(3, 4),
        )
        if resp.ok:
            data = resp.json()
            doc_type = data.get("WetgevingDocumentType", "")
            opschrift = data.get("Opschrift", "")
            datum_str = _format_dutch_date(data.get("Datum", ""))
            parts = [doc_type, f"van {datum_str}" if datum_str else "", opschrift]
            title = " ".join(p for p in parts if p).strip()
            return title or str(doc_id)
    except Exception:
        pass
    return str(doc_id)


# ── Data loading ──────────────────────────────────────────────────────────────


_BINARY_MAP = {"1": "ja", "0": "nee", "ja": "ja", "nee": "nee"}


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize all binary (0/1) label columns to 'ja'/'nee'."""
    for col in BINARY_LABEL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).map(_BINARY_MAP).fillna("nee")
    return df


def available_label_cols(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return (col, display_name) pairs for label columns present in *df*."""
    return [(col, name) for col, name in SELECTABLE_LABEL_COLS if col in df.columns]


def select_label_col(df: pd.DataFrame, chosen_col: str) -> pd.DataFrame:
    """Return a copy of *df* with *chosen_col* exposed as LABEL_COL."""
    if chosen_col == LABEL_COL:
        return df
    df = df.copy()
    df[LABEL_COL] = df[chosen_col]
    return df


@st.cache_data(show_spinner="Bestand laden...")
def load_labeled_csv(rel_path: str) -> pd.DataFrame:
    df = pd.read_csv(APP_DIR / rel_path, dtype=str)
    df = _normalize_df(df)
    if CONFIDENCE_COL in df.columns:
        df[CONFIDENCE_COL] = pd.to_numeric(df[CONFIDENCE_COL], errors="coerce")
    if LABEL_COL in df.columns:
        df[LABEL_COL] = df[LABEL_COL].str.strip().str.lower()
    if GT_LABEL_COL in df.columns:
        df[GT_LABEL_COL] = df[GT_LABEL_COL].str.strip().str.lower()
    return df


def guess_sentence_col(columns: list[str]) -> str | None:
    lower = {c.lower(): c for c in columns}
    for name in SENTENCE_CANDIDATES:
        if name in lower:
            return lower[name]
    return columns[0] if columns else None


# ── Metrics helpers ───────────────────────────────────────────────────────────


def label_counts(df: pd.DataFrame) -> tuple[int, int, int]:
    total = len(df)
    ja = int((df[LABEL_COL] == "ja").sum()) if LABEL_COL in df.columns else 0
    nee = int((df[LABEL_COL] == "nee").sum()) if LABEL_COL in df.columns else 0
    return total, ja, nee


def has_ground_truth(df: pd.DataFrame) -> bool:
    return (
        GT_LABEL_COL in df.columns
        and df[GT_LABEL_COL].str.strip().replace("", float("nan")).notna().any()
    )


def confusion_counts(df: pd.DataFrame) -> dict[str, int]:
    if ERROR_TYPE_COL not in df.columns:
        return {}
    counts = df[ERROR_TYPE_COL].value_counts(dropna=True).to_dict()
    return {k: int(v) for k, v in counts.items()}


# ── Chart helpers ─────────────────────────────────────────────────────────────


def pie_chart(ja: int, nee: int) -> go.Figure:
    fig = px.pie(
        values=[ja, nee],
        names=["JA", "NEE"],
        color_discrete_sequence=["#2ecc71", "#e74c3c"],
        hole=0.4,
    )
    fig.update_traces(textinfo="percent+value")
    fig.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=280)
    return fig


def confidence_histogram(df: pd.DataFrame) -> go.Figure:
    col_data = df[CONFIDENCE_COL].dropna() if CONFIDENCE_COL in df.columns else pd.Series([], dtype=float)
    if col_data.empty:
        return go.Figure()

    fig = px.histogram(
        col_data,
        nbins=20,
        color_discrete_sequence=["#3498db"],
        labels={"value": "Confidence", "count": "Aantal"},
    )
    fig.update_layout(
        xaxis_title="Confidence",
        yaxis_title="Aantal zinnen",
        showlegend=False,
        margin=dict(t=20, b=40, l=40, r=20),
        height=280,
    )
    return fig


def comparison_bar_chart(rows: list[dict]) -> go.Figure:
    labels = [r["Bestand"] for r in rows]
    ja_vals = [r["JA"] for r in rows]
    nee_vals = [r["NEE"] for r in rows]

    fig = go.Figure(data=[
        go.Bar(name="JA", x=labels, y=ja_vals, marker_color="#2ecc71"),
        go.Bar(name="NEE", x=labels, y=nee_vals, marker_color="#e74c3c"),
    ])
    fig.update_layout(
        barmode="stack",
        xaxis_tickangle=-30,
        yaxis_title="Aantal zinnen",
        margin=dict(t=20, b=120, l=40, r=20),
        height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def confusion_chart(counts: dict[str, int]) -> go.Figure:
    order = ["TP", "TN", "FP", "FN"]
    colors = {"TP": "#2ecc71", "TN": "#3498db", "FP": "#e74c3c", "FN": "#e67e22"}
    keys = [k for k in order if k in counts]
    vals = [counts[k] for k in keys]
    clrs = [colors[k] for k in keys]

    fig = px.bar(x=keys, y=vals, color=keys, color_discrete_map=colors,
                 labels={"x": "", "y": "Aantal"})
    fig.update_layout(showlegend=False, margin=dict(t=10, b=30, l=40, r=10), height=220)
    return fig


# ── Single-file view ──────────────────────────────────────────────────────────


def render_single_file(df: pd.DataFrame, file_label: str) -> None:
    sentence_col = guess_sentence_col(df.columns.tolist())

    # ── Label column selector ────────────────────────────────────────────
    avail = available_label_cols(df)
    if len(avail) > 1:
        col_options = [col for col, _ in avail]
        col_labels = [name for _, name in avail]
        default_idx = next(
            (i for i, col in enumerate(col_options) if col == LABEL_COL), 0
        )
        chosen_col = st.selectbox(
            "Labelkolom",
            col_options,
            index=default_idx,
            format_func=lambda c: dict(avail).get(c, c),
            key=f"label_col_{file_label}",
        )
        df = select_label_col(df, chosen_col)

    total, ja, nee = label_counts(df)

    # ── Metrics row ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Totaal zinnen", total)
    c2.metric("JA", f"{ja} ({ja/total*100:.1f}%)" if total else "0")
    c3.metric("NEE", f"{nee} ({nee/total*100:.1f}%)" if total else "0")
    if CONFIDENCE_COL in df.columns and df[CONFIDENCE_COL].notna().any():
        avg_conf = df[CONFIDENCE_COL].mean()
        c4.metric("Gem. confidence", f"{avg_conf:.1f}")

    if MODEL_COL in df.columns:
        model_val = df[MODEL_COL].dropna().iloc[0] if df[MODEL_COL].notna().any() else "?"
        st.caption(f"Model: **{model_val}**  |  Bestand: `{file_label}`")

    # ── Charts ───────────────────────────────────────────────────────────
    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("Labelverdeling")
        st.plotly_chart(pie_chart(ja, nee), use_container_width=True)
    with ch2:
        st.subheader("Confidence verdeling")
        st.plotly_chart(confidence_histogram(df), use_container_width=True)

    # ── Ground truth ─────────────────────────────────────────────────────
    if has_ground_truth(df):
        st.subheader("Ground truth evaluatie")
        counts = confusion_counts(df)
        if counts:
            tp = counts.get("TP", 0)
            tn = counts.get("TN", 0)
            fp = counts.get("FP", 0)
            fn = counts.get("FN", 0)
            precision = tp / (tp + fp) if (tp + fp) else 0
            recall = tp / (tp + fn) if (tp + fn) else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Precision", f"{precision:.2f}")
            m2.metric("Recall", f"{recall:.2f}")
            m3.metric("F1", f"{f1:.2f}")
            m4.metric("Accuracy", f"{(tp+tn)/(tp+tn+fp+fn):.2f}" if (tp+tn+fp+fn) else "—")
            m5.metric("GT zinnen", tp + tn + fp + fn)

            st.plotly_chart(confusion_chart(counts), use_container_width=True)

    # ── Sentence browser ─────────────────────────────────────────────────
    st.subheader("Zinnen browsen")

    f1, f2, f3 = st.columns([2, 2, 3])
    with f1:
        label_filter = st.selectbox("Label", ["alles", "ja", "nee"], key="lf_single")
    with f2:
        conf_min = 0
        conf_max = 100
        conf_range = conf_min
        if CONFIDENCE_COL in df.columns and df[CONFIDENCE_COL].notna().any():
            conf_min = int(df[CONFIDENCE_COL].min())
            conf_max = int(df[CONFIDENCE_COL].max())
        if conf_min < conf_max:
            conf_range = st.slider(
                "Min. confidence", conf_min, conf_max, conf_min, key="cf_single"
            )
        else:
            st.caption(f"Confidence: {conf_min} (alle zinnen gelijk)")
    with f3:
        search_term = st.text_input("Zoek in tekst", key="search_single", placeholder="Zoekwoord…")

    view = df.copy()
    if label_filter != "alles" and LABEL_COL in view.columns:
        view = view[view[LABEL_COL] == label_filter]
    if CONFIDENCE_COL in view.columns:
        view = view[view[CONFIDENCE_COL].fillna(0) >= conf_range]
    if search_term and sentence_col and sentence_col in view.columns:
        view = view[view[sentence_col].str.contains(search_term, case=False, na=False)]

    st.caption(f"{len(view)} zinnen zichtbaar")

    if sentence_col:
        display_cols = [c for c in [
            sentence_col, LABEL_COL, CONFIDENCE_COL, FORMULERING_COL,
            GT_LABEL_COL, ERROR_TYPE_COL,
        ] if c in view.columns]
        st.dataframe(
            view[display_cols].reset_index(drop=True),
            use_container_width=True,
            height=420,
            column_config={
                sentence_col: st.column_config.TextColumn("Zin", width="large"),
                LABEL_COL: st.column_config.TextColumn("Label", width="small"),
                CONFIDENCE_COL: st.column_config.NumberColumn("Conf.", format="%d", width="small"),
                FORMULERING_COL: st.column_config.TextColumn("Formulering", width="medium"),
                GT_LABEL_COL: st.column_config.TextColumn("GT", width="small"),
                ERROR_TYPE_COL: st.column_config.TextColumn("Type", width="small"),
            },
        )

    # ── Download ─────────────────────────────────────────────────────────
    st.download_button(
        "Download gefilterde resultaten (.csv)",
        view.to_csv(index=False).encode("utf-8"),
        file_name=f"gefilterd_{Path(file_label).stem}.csv",
        mime="text/csv",
    )


# ── Multi-file comparison ─────────────────────────────────────────────────────


def build_record_key(df: pd.DataFrame) -> pd.Series:
    for col in ("_record_id",):
        if col in df.columns:
            return df[col].astype(str)
    key_parts = []
    for col in ("doc_id", "paragraph_number", "sentence_number"):
        if col in df.columns:
            key_parts.append(df[col].astype(str))
    if key_parts:
        result = key_parts[0]
        for part in key_parts[1:]:
            result = result + "_" + part
        return result
    return df.index.astype(str)


def render_comparison(files: list[str]) -> None:
    dfs: dict[str, pd.DataFrame] = {}
    for f in files:
        dfs[f] = load_labeled_csv(f)

    short_names = [Path(f).stem for f in files]

    # ── Label column selector (union of all available) ───────────────────
    all_avail_cols: dict[str, str] = {}
    for df in dfs.values():
        for col, name in available_label_cols(df):
            all_avail_cols.setdefault(col, name)
    if len(all_avail_cols) > 1:
        col_options = list(all_avail_cols.keys())
        default_idx = next(
            (i for i, c in enumerate(col_options) if c == LABEL_COL), 0
        )
        chosen_col = st.selectbox(
            "Labelkolom",
            col_options,
            index=default_idx,
            format_func=lambda c: all_avail_cols.get(c, c),
            key="label_col_comparison",
        )
        dfs = {f: select_label_col(df, chosen_col) for f, df in dfs.items()}

    # ── Summary bar chart ────────────────────────────────────────────────
    st.subheader("Overzicht per bestand")
    rows = []
    for f, short in zip(files, short_names):
        total, ja, nee = label_counts(dfs[f])
        rows.append({
            "Bestand": short,
            "JA": ja,
            "NEE": nee,
            "Totaal": total,
            "JA %": f"{ja/total*100:.1f}%" if total else "—",
        })

    summary_df = pd.DataFrame(rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    st.plotly_chart(comparison_bar_chart(rows), use_container_width=True)

    # ── Sentence-level disagreement ──────────────────────────────────────
    st.subheader("Zinnen met afwijkend label")

    merged: pd.DataFrame | None = None
    for f, short in zip(files, short_names):
        df = dfs[f].copy()
        df["_key"] = build_record_key(df)
        sentence_col = guess_sentence_col(df.columns.tolist())
        keep_cols = ["_key"] + ([sentence_col] if sentence_col else [])
        if LABEL_COL in df.columns:
            keep_cols.append(LABEL_COL)
        if CONFIDENCE_COL in df.columns:
            keep_cols.append(CONFIDENCE_COL)

        sub = df[keep_cols].rename(columns={
            LABEL_COL: f"label_{short}",
            CONFIDENCE_COL: f"conf_{short}",
        })
        if merged is None:
            merged = sub
        else:
            sentence_col_in_merged = guess_sentence_col(
                [c for c in merged.columns if c != "_key"]
            )
            drop = [c for c in sub.columns if c in merged.columns and c not in ("_key",)]
            sub_clean = sub.drop(columns=[c for c in drop if c != "_key"])
            merged = merged.merge(sub_clean, on="_key", how="outer")

    if merged is None or len(merged) == 0:
        st.info("Geen zinnen gevonden om te vergelijken.")
        return

    label_cols = [c for c in merged.columns if c.startswith("label_")]
    if len(label_cols) >= 2:
        def is_disagreement(row):
            vals = [str(row[c]).strip().lower() for c in label_cols if pd.notna(row[c]) and str(row[c]).strip()]
            unique = set(vals)
            return len(unique) > 1

        disagreement_mask = merged.apply(is_disagreement, axis=1)
        n_disagree = int(disagreement_mask.sum())
        n_total = len(merged)
        agreement_pct = (n_total - n_disagree) / n_total * 100 if n_total else 0

        m1, m2, m3 = st.columns(3)
        m1.metric("Totaal gemeenschappelijke zinnen", n_total)
        m2.metric("Overeenkomst", f"{agreement_pct:.1f}%")
        m3.metric("Afwijkend", n_disagree)

        disagree_df = merged[disagreement_mask].reset_index(drop=True)
        sentence_col_disp = guess_sentence_col([c for c in merged.columns if c != "_key"])
        show_cols = (
            ([sentence_col_disp] if sentence_col_disp and sentence_col_disp in disagree_df.columns else [])
            + label_cols
        )
        st.dataframe(
            disagree_df[show_cols],
            use_container_width=True,
            height=400,
            column_config={
                sentence_col_disp: st.column_config.TextColumn("Zin", width="large"),
            } if sentence_col_disp else {},
        )

        st.download_button(
            "Download afwijkende zinnen (.csv)",
            disagree_df.to_csv(index=False).encode("utf-8"),
            file_name="afwijkende_zinnen.csv",
            mime="text/csv",
        )
    else:
        st.info("Niet genoeg labelkolommen om te vergelijken.")


# ── Manual labelling ──────────────────────────────────────────────────────────


def find_existing_label_files(selected_file: str, output_path: str) -> list[Path]:
    """All labelled-output CSVs that share the selected input's stem.

    A new labelling session typically writes to a fresh ``*_gelabeld_N.csv``
    file, but earlier sessions may already have labelled some sentences in
    sibling ``*_gelabeld*.csv`` files. Gathering them all lets a new session
    skip those sentences instead of re-labelling them.
    """
    stem = Path(selected_file).stem
    found = set(APP_DIR.glob(f"{stem}_gelabeld*.csv"))
    out = Path(output_path)
    if out.exists():
        found.add(out)
    return sorted(found)


def load_label_progress(output_paths) -> set[str]:
    """Union of already-labelled record keys across one or more output CSVs.

    Accepts a single path or an iterable of paths so a new session can load
    the labels of all earlier sessions for the same input.
    """
    if isinstance(output_paths, (str, Path)):
        output_paths = [output_paths]
    keys: set[str] = set()
    for output_path in output_paths:
        path = Path(output_path)
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, usecols=[OUT_KEY_COL], dtype=str)
            keys.update(df[OUT_KEY_COL].dropna())
        except Exception:
            continue
    return keys


def save_label_row(output_path: str, row_data: dict) -> None:
    path = Path(output_path)
    df_row = pd.DataFrame([row_data])
    if path.exists():
        df_row.to_csv(path, mode="a", header=False, index=False)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        df_row.to_csv(path, index=False)


def render_labelling(files: list[str]) -> None:
    with st.sidebar:
        st.header("Bestand")
        default_file = "data_kw/all_nocompounds.csv"
        default_file_idx = files.index(default_file) if default_file in files else 0
        selected_file = st.selectbox("Invoerbestand", files, index=default_file_idx, key="lbl_file")

        df_raw = load_labeled_csv(selected_file)
        avail = available_label_cols(df_raw)

        topic = infer_topic_from_path(selected_file)
        stats_keywords = load_keyword_list("keywords_stats.txt")
        topic_keywords = (
            load_keyword_list(f"keyword_files_cleaned/keywords_{topic}.txt")
            if topic else []
        )

        st.divider()
        st.header("Filter")
        only_positives = st.checkbox("Alleen keyword-positieven", value=True, key="lbl_only_pos",
                                     help="Toon enkel zinnen met minstens één keyword-label = ja")
        pos_cols: list[str] = []
        if only_positives:
            avail_kw = [(col, name) for col, name in KW_POS_COLS if col in df_raw.columns]
            for col, name in avail_kw:
                default_checked = (col == "combined_label")
                if st.checkbox(name, value=default_checked, key=f"lbl_pos_{col}"):
                    pos_cols.append(col)

        filter_col = None
        filter_val = "alle"
        if avail and not only_positives:
            col_opts = ["geen filter"] + [c for c, _ in avail]
            col_sel = st.selectbox(
                "Labelkolom",
                col_opts,
                format_func=lambda c: "geen filter" if c == "geen filter" else dict(avail).get(c, c),
                key="lbl_filter_col",
            )
            filter_col = None if col_sel == "geen filter" else col_sel
            if filter_col:
                filter_val = st.selectbox("Waarde", ["alle", "ja", "nee"], key="lbl_filter_val")

        st.divider()
        st.header("Weergave")
        show_titles = st.checkbox("Toon documenttitels", value=True, key="lbl_show_titles",
                                  help="Haalt titels op via de Codex API (gecached)")

        st.divider()
        st.header("Output")
        default_out = str(APP_DIR / f"{Path(selected_file).stem}_gelabeld_3.csv")
        output_path = st.text_input("Output CSV", value=default_out, key="lbl_output")

        batch_size = st.slider("Batchgrootte", 1, 20, 5, key="lbl_batch")

    # Build working dataframe
    df = df_raw.copy()
    df[OUT_KEY_COL] = build_record_key(df)
    if only_positives and pos_cols:
        pos_mask = pd.Series(False, index=df.index)
        for col in pos_cols:
            if col in df.columns:
                pos_mask |= (df[col] == "ja")
        df = df[pos_mask].reset_index(drop=True)
    elif filter_col and filter_val != "alle" and filter_col in df.columns:
        df = df[df[filter_col] == filter_val].reset_index(drop=True)

    # Shuffle so passages aren't labelled in document/topic order (the combined
    # files are grouped by topic). A fixed seed keeps the order stable across the
    # frequent Streamlit reruns, so pagination doesn't jump around.
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Auto-load existing labels from every prior session for this input, so a
    # new session skips sentences that are already labelled anywhere.
    existing_files = find_existing_label_files(selected_file, output_path)
    labelled_keys = load_label_progress(existing_files)
    unlabelled = df[~df[OUT_KEY_COL].isin(labelled_keys)].reset_index(drop=True)
    n_total = len(df)
    n_done = n_total - len(unlabelled)

    if existing_files:
        names = ", ".join(f"`{p.name}`" for p in existing_files)
        st.caption(f"Bestaande labels geladen uit {len(existing_files)} "
                   f"bestand(en): {names}")

    # Progress header
    c1, c2, c3 = st.columns(3)
    c1.metric("Totaal", n_total)
    c2.metric("Gelabeld", n_done)
    c3.metric("Resterend", len(unlabelled))
    if n_total > 0:
        st.progress(n_done / n_total)

    if len(unlabelled) == 0:
        st.success("Alle zinnen zijn gelabeld!")
        if Path(output_path).exists():
            st.download_button(
                "Download resultaten",
                Path(output_path).read_text(encoding="utf-8"),
                file_name=Path(output_path).name,
                mime="text/csv",
            )
        return

    # Pagination state
    if "lbl_page" not in st.session_state:
        st.session_state.lbl_page = 0
    n_pages = max(1, (len(unlabelled) + batch_size - 1) // batch_size)
    if st.session_state.lbl_page >= n_pages:
        st.session_state.lbl_page = n_pages - 1
    page = st.session_state.lbl_page
    batch = unlabelled.iloc[page * batch_size:(page + 1) * batch_size]

    st.caption(f"Pagina {page + 1}/{n_pages}")
    sentence_col = guess_sentence_col(df.columns.tolist())

    # Prefetch this batch's document titles up front with visible feedback, so a
    # slow Codex API shows a spinner instead of an apparent freeze. Each title is
    # cached, so the per-row lookups below are then instant.
    if show_titles and "doc_id" in batch.columns:
        doc_ids = batch["doc_id"].dropna().unique()
        if len(doc_ids):
            with st.spinner("Documenttitels ophalen…"):
                for did in doc_ids:
                    fetch_doc_title(int(did))

    with st.form("labelling_form"):
        row_labels: dict[str, dict[str, str]] = {}

        for i in range(len(batch)):
            row = batch.iloc[i]
            row_key = str(row[OUT_KEY_COL])
            zin = str(row[sentence_col]) if sentence_col else ""

            # Prefer the layout-preserving text for display (keeps the original
            # web-page line structure: articles, § paragraphs, list items).
            display_text = zin
            if "original_zin" in row.index and pd.notna(row.get("original_zin")):
                original_text = str(row["original_zin"]).strip()
                if original_text:
                    display_text = original_text

            # The Codex text uses a backtick as the opening quotation mark
            # (`term'). Left as-is, st.markdown reads it as the start of an
            # inline-code span and renders everything up to the next backtick as
            # grey monospace (with <br> shown literally). Swap it for a real
            # left single quote — 1-for-1 so keyword-match offsets stay valid.
            display_text = display_text.replace("`", "‘")

            # Document title
            if show_titles and "doc_id" in row.index and pd.notna(row["doc_id"]):
                title = fetch_doc_title(int(row["doc_id"]))
                st.caption(f"**Document:** {title}")

            # Show matched keyword(s) per label column, highlight them in the text
            kw_parts = []
            matched_spans: list[tuple[int, int, str]] = []
            # Keywords precomputed during labelling. These work even for the
            # combined "all" files (where a single topic can't be inferred from
            # the path), so prefer them over recomputing against a keyword list.
            found_col_for = {
                "stats_label": "stats_keywords_found",
                "topic_label": "topic_keywords_found",
            }
            for col, name in avail:
                if col not in row.index or pd.isna(row[col]):
                    continue
                found_col = found_col_for.get(col)
                kw_list_for_col = stats_keywords if col == "stats_label" else (
                    topic_keywords if col == "topic_label" else None
                )
                if found_col and found_col in row.index and pd.notna(row.get(found_col)) \
                        and str(row[found_col]).strip():
                    matched_kw = [k.strip() for k in str(row[found_col]).split(",") if k.strip()]
                    matched_spans.extend(find_keyword_spans(display_text, matched_kw))
                    val = ", ".join(sorted(set(matched_kw)))
                elif kw_list_for_col:
                    spans = find_keyword_spans(display_text, kw_list_for_col)
                    matched_spans.extend(spans)
                    matched_kw = sorted({kw for _, _, kw in spans})
                    val = ", ".join(matched_kw) if matched_kw else "nee"
                else:
                    val = row[col]
                kw_parts.append(f"**{name}**: {val}")
            if kw_parts:
                st.caption("  |  ".join(kw_parts))

            # Which topic matched and from which folder — the combined files mix
            # sentences from many topics, so show this explicitly.
            if "folder" in row.index and pd.notna(row.get("folder")):
                folder = str(row["folder"])
                topic_found = infer_topic_from_path(folder) or folder
                st.caption(f"**Topic:** {topic_found}  ·  **Folder:** `{folder}`")

            # Render inside a blockquote, preserving line breaks (<br>) so the
            # original layout stays readable.
            if matched_spans:
                body = highlight_text(display_text, matched_spans)
            else:
                body = display_text
            st.markdown(f"> {body.replace(chr(10), '<br>')}", unsafe_allow_html=True)

            c_stat, c_topic = st.columns(2)
            with c_stat:
                stat = st.text_input("Behoefte", value="", key=f"stat_{row_key}")
            with c_topic:
                topic_val = st.text_input("Topic (subthema)", value="", key=f"topic_{row_key}")
            c_agg, c_link = st.columns(2)
            with c_agg:
                agg = st.radio("Geaggregeerd", ["—", "Ja", "Nee"],
                               horizontal=True, index=0, key=f"agg_{row_key}")
            with c_link:
                link = st.radio("Link aanwezig topic - statistiek", ["—", "Ja", "Nee"],
                                horizontal=True, index=0, key=f"link_{row_key}")

            row_labels[row_key] = {
                "_row": row,
                OUT_STAT_COL:  stat.strip(),
                OUT_AGG_COL:   agg.lower()  if agg  != "—" else "",
                OUT_TOPIC_COL: topic_val.strip(),
                OUT_LINK_COL:  link.lower() if link != "—" else "",
            }
            st.divider()

        btn1, btn2 = st.columns(2)
        with btn1:
            submitted = st.form_submit_button("Bewaar batch", type="primary", use_container_width=True)
        with btn2:
            proceeded = st.form_submit_button("Doorgaan →", use_container_width=True,
                                              help="Sla deze batch over zonder labels op te slaan")

    if submitted:
        saved = 0
        for row_key, data in row_labels.items():
            stat  = data[OUT_STAT_COL]
            agg   = data[OUT_AGG_COL]
            topic_val = data[OUT_TOPIC_COL]
            link  = data[OUT_LINK_COL]
            if not stat and not agg and not topic_val and not link:
                continue
            row = data["_row"]
            out: dict = {OUT_KEY_COL: row_key}
            for col in ("doc_id", "paragraph_number", "sentence_number"):
                if col in row.index:
                    out[col] = row[col]
            if sentence_col:
                out[sentence_col] = row[sentence_col]
            for col, _ in avail:
                if col in row.index:
                    out[col] = row[col]
            out[OUT_STAT_COL]  = stat
            out[OUT_AGG_COL]   = agg
            out[OUT_TOPIC_COL] = topic_val
            out[OUT_LINK_COL]  = link
            out[OUT_TS_COL]   = datetime.now().isoformat(timespec="seconds")
            save_label_row(output_path, out)
            saved += 1

        if saved > 0:
            st.toast(f"{saved} label(s) opgeslagen.")
            st.rerun()
        else:
            st.warning("Geen labels geselecteerd — kies Ja of Nee voor minstens één zin.")

    if proceeded:
        for i in range(len(batch)):
            row = batch.iloc[i]
            row_key = str(row[OUT_KEY_COL])
            out: dict = {OUT_KEY_COL: row_key}
            for col in ("doc_id", "paragraph_number", "sentence_number"):
                if col in row.index:
                    out[col] = row[col]
            if sentence_col:
                out[sentence_col] = row[sentence_col]
            out[OUT_STAT_COL]  = ""
            out[OUT_AGG_COL]   = ""
            out[OUT_TOPIC_COL] = ""
            out[OUT_LINK_COL]  = ""
            out[OUT_TS_COL]   = datetime.now().isoformat(timespec="seconds")
            save_label_row(output_path, out)
        st.session_state.lbl_page = min(page + 1, n_pages - 1)
        st.rerun()

    # Page navigation
    nc1, nc2, nc3 = st.columns([1, 3, 1])
    with nc1:
        if st.button("← Vorige", disabled=(page == 0), use_container_width=True, key="lbl_prev"):
            st.session_state.lbl_page = page - 1
            st.rerun()
    with nc2:
        jump = st.number_input("Pagina", min_value=1, max_value=n_pages,
                               value=page + 1, step=1, key="lbl_jump")
        if jump != page + 1:
            st.session_state.lbl_page = jump - 1
            st.rerun()
    with nc3:
        if st.button("Volgende →", disabled=(page >= n_pages - 1), use_container_width=True, key="lbl_next"):
            st.session_state.lbl_page = page + 1
            st.rerun()

    with st.sidebar:
        st.divider()
        if Path(output_path).exists():
            st.download_button(
                "Download resultaten",
                Path(output_path).read_text(encoding="utf-8"),
                file_name=Path(output_path).name,
                mime="text/csv",
            )


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    st.set_page_config(page_title="Label Results Viewer", layout="wide")
    st.title("Label Results Viewer")
    st.caption("Visualiseer en vergelijk de output van statistical_labelling_tool.")

    all_files = discover_labeled_files()
    if not all_files:
        st.error("Geen gelabelde CSV-bestanden gevonden (zoekt naar *_gelabeld.csv en */test_labeled/*.csv en */labels/**/*.csv).")
        st.stop()

    with st.sidebar:
        st.header("Bestanden")

        roots = sorted(set(Path(f).parts[0] for f in all_files))
        if len(roots) > 1:
            root_options = ["(alle)"] + roots
            default_root_idx = root_options.index("data_kw") if "data_kw" in root_options else 0
            root_filter = st.selectbox(
                "Root directory",
                root_options,
                index=default_root_idx,
                key="root_filter",
            )
            if root_filter != "(alle)":
                all_files = filter_files_by_root(all_files, root_filter)

        if not all_files:
            st.warning("Geen bestanden onder de gekozen root directory.")
            st.stop()

        mode = st.radio("Modus", ["Enkel bestand", "Vergelijking", "Labellen"], horizontal=True, index=2)

        if mode == "Enkel bestand":
            default_file_idx = all_files.index("data_kw/all_nocompounds.csv") if "data_kw/all_nocompounds.csv" in all_files else 0
            selected_file = st.selectbox("Bestand", all_files, index=default_file_idx)
            selected_files = [selected_file]
        elif mode == "Vergelijking":
            selected_files = st.multiselect(
                "Bestanden (kies 2 of meer)",
                all_files,
                default=all_files[:2] if len(all_files) >= 2 else all_files,
            )
        else:
            selected_files = []  # handled inside render_labelling

    if mode == "Enkel bestand":
        df = load_labeled_csv(selected_files[0])
        render_single_file(df, selected_files[0])
    elif mode == "Labellen":
        render_labelling(all_files)
    else:
        if len(selected_files) < 2:
            st.warning("Selecteer minstens 2 bestanden voor een vergelijking.")
        else:
            render_comparison(selected_files)

            st.divider()
            st.subheader("Detail per bestand")
            tab_labels = [Path(f).stem[:40] for f in selected_files]
            tabs = st.tabs(tab_labels)
            for tab, f in zip(tabs, selected_files):
                with tab:
                    df = load_labeled_csv(f)
                    render_single_file(df, f)


if __name__ == "__main__":
    main()
else:
    main()
