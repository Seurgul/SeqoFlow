"""Download the bio, legal and patent tables used by SeqoFlow."""

import argparse
import json
import re
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq
from datasets import load_dataset_builder
from huggingface_hub import HfFileSystem, hf_hub_download

DATA = Path(__file__).resolve().parent
SCHEMA = DATA.parent / "schema"
SOURCES = {
    "bio": ("BioDEX/BioDEX-Reactions", "test"),
    "legal": ("isaacus/open-australian-legal-corpus", "corpus"),
    "patent": ("allenai/us-patents", "validation"),
}


def columns(dataset, table):
    return json.loads((SCHEMA / dataset / f"{table}.json").read_text())


def decompose_documents(df, max_chars=5000):
    categories = [
        "metadata",
        "preliminary",
        "definitions",
        "provisions",
        "reasons",
        "orders",
        "schedules",
        "history",
    ]

    tables = {name: [] for name in categories}
    main_rows = []

    # Match against complete heading text, rather than arbitrary substrings.
    preliminary_heading = re.compile(
        r"^(?:short title|commencement|citation|"
        r"objects?|purposes?|application|scope|"
        r"application of (?:act|regulations|part|division))$",
        re.I,
    )
    definitions_heading = re.compile(
        r"^(?:interpretation|definitions|"
        r"meaning of .+|definition of .+)$",
        re.I,
    )
    reasons_heading = re.compile(
        r"^(?:judgment|ex tempore judgment|"
        r"reasons(?: for (?:decision|judgment))?)$",
        re.I,
    )
    orders_heading = re.compile(
        r"^(?:orders?(?: and directions)?|"
        r"directions|final orders|disposition)$",
        re.I,
    )
    decision_section_heading = re.compile(
        r"^(?:background|facts|factual findings|legal principles|"
        r"consideration|discussion|analysis|conclusion[s]?|"
        r"affidavits|evidence|submissions|"
        r"nature of the application(?: and background)?|"
        r"matters arising .+|specific issues .+)$",
        re.I,
    )

    metadata_label = re.compile(
        r"^\s*(?:medium neutral citation|hearing dates?|"
        r"date of orders|decision date|jurisdiction|before|"
        r"decision|catchwords|category|parties|representation|"
        r"file number(?:\(s\))?|publication restriction|"
        r"legislation cited|cases cited)\s*:",
        re.I | re.M,
    )

    # Numbered legislative headings:
    # 1—Short title, 1. Short title, 1 Short title, 3A—...
    provision_heading = re.compile(
        r"^\s*\d+[A-Za-z]{0,2}"
        r"(?:\s*[—–]\s*|\.\s+|\s+)"
        r"(?P<title>[A-Z][^\n]{0,180})$"
    )
    hierarchy_heading = re.compile(
        r"^\s*(?P<kind>Part|Division|Chapter)\s+"
        r"[A-Za-z0-9]+(?:\s*[—–:.-]\s*|\s+)"
        r"(?P<title>.+)$",
        re.I,
    )
    schedule_heading = re.compile(
        r"^\s*(?:Schedule|Annexure|Appendix)"
        r"(?:\s+[A-Za-z0-9]+)?"
        r"(?:\s*[—–:.-]\s*.*|\s+.*)?$",
        re.I,
    )

    publication_start = re.compile(
        r"^\s*(?:"
        r"DISCLAIMER\b|"
        r"Displayed and numbered\b|"
        r"Notified in the Gazette\b|"
        r"This .+ is administered in\b|"
        r"I hereby certify\b|"
        r"Decision last updated\s*:|"
        r"Editor['’]s note\b|"
        r"©|"
        r"\*{5,}"
        r")",
        re.I,
    )
    attachment_line = re.compile(
        r"\(\s*[\d.]+\s*(?:KB|MB|GB)\s*,\s*"
        r"(?:pdf|docx?|xlsx?)\s*\)\s*$",
        re.I,
    )

    def clean_heading(line):
        return re.sub(r"\s+", " ", line).strip().rstrip(":").strip()

    def heading_category(heading, default):
        if definitions_heading.fullmatch(heading):
            return "definitions"
        if preliminary_heading.fullmatch(heading):
            return "preliminary"
        return default

    for doc_id, (source_index, row) in enumerate(df.iterrows()):
        value = row.get("text", "")
        raw = value if isinstance(value, str) else ""

        # Preserve line boundaries within each original block.
        blocks = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n\n")

        type_value = row.get("type", "")
        source_type = type_value if isinstance(type_value, str) else ""

        is_decision = (
            source_type.lower() == "decision"
            or bool(metadata_label.search(raw))
            or bool(re.search(
                r"^\s*(?:Judgment|REASONS FOR DECISION|"
                r"Ex tempore judgment)\s*$",
                raw,
                re.I | re.M,
            ))
        )
        is_legislation = (
            source_type.lower() in {
                "primary_legislation", "secondary_legislation", "bill"
            }
            or bool(re.search(
                r"\b(?:Act|Regulations|Bill|Proclamation|Order)\b",
                raw[:1000],
            ))
        )

        collected = {name: [] for name in categories}

        # Decision front matter is consistently useful metadata.
        # Legislative title/preamble blocks are collected separately below.
        state = "metadata" if is_decision else None
        in_contents = False
        body_started = False
        publication_mode = False
        amendment_payload = False

        for block in blocks:
            lines = block.split("\n")

            for line in lines:
                heading = clean_heading(line)

                if not heading:
                    if state and not in_contents and not publication_mode:
                        collected[state].append("")
                    continue

                if heading.lower() in {"contents", "table of contents"}:
                    in_contents = True
                    state = None
                    continue

                # Original block boundaries help distinguish contents entries
                # from repeated headings at the beginning of the actual body.
                if in_contents:
                    enacting = bool(re.match(
                        r"^The Parliament\b.*\benacts\b", heading, re.I
                    ))
                    body_block = (
                        line == lines[0]
                        and any(
                            re.search(
                                r"\b(?:may be cited|means|"
                                r"comes? into operation|"
                                r"takes? effect|must|shall)\b",
                                later,
                                re.I,
                            )
                            for later in lines[1:]
                        )
                    )
                    if enacting or body_block:
                        in_contents = False
                        body_started = True
                        state = "provisions"
                    else:
                        continue

                # History may occur after a separator/publication material.
                if heading.lower() == "legislative history":
                    state = "history"
                    publication_mode = False
                    collected[state].append(line)
                    continue

                if (
                    is_decision
                    and heading.lower() == "amendments"
                    and body_started
                ):
                    state = "history"
                    publication_mode = False
                    collected[state].append(line)
                    continue

                if publication_start.match(line):
                    publication_mode = True
                    state = None
                    continue

                if publication_mode or attachment_line.search(line):
                    continue

                if is_decision:
                    if reasons_heading.fullmatch(heading):
                        state = "reasons"
                        body_started = True
                    elif body_started and orders_heading.fullmatch(heading):
                        state = "orders"
                    elif (
                        body_started
                        and decision_section_heading.fullmatch(heading)
                    ):
                        state = "reasons"

                    if state:
                        collected[state].append(line)
                    continue

                if not is_legislation:
                    # Unknown document families: keep only explicit common
                    # headings and their following content.
                    if definitions_heading.fullmatch(heading):
                        state = "definitions"
                    elif preliminary_heading.fullmatch(heading):
                        state = "preliminary"
                    if state:
                        collected[state].append(line)
                    continue

                if schedule_heading.fullmatch(heading):
                    state = "schedules"
                    body_started = True
                    amendment_payload = False

                elif hierarchy_heading.fullmatch(heading):
                    match = hierarchy_heading.fullmatch(heading)
                    state = heading_category(
                        clean_heading(match.group("title")),
                        "provisions",
                    )
                    body_started = True
                    amendment_payload = False

                elif (
                    not amendment_payload
                    and provision_heading.fullmatch(line)
                ):
                    match = provision_heading.fullmatch(line)
                    # Keep schedule provisions inside their schedule.
                    default = (
                        "schedules" if state == "schedules" else "provisions"
                    )
                    state = heading_category(
                        clean_heading(match.group("title")),
                        default,
                    )
                    body_started = True

                elif re.match(
                    r"^(?:Preamble|An Act to\b|A Bill For\b|"
                    r"The Parliament\b)",
                    heading,
                    re.I,
                ):
                    state = "metadata"

                elif re.match(
                    r"^(?:I make the following\b|"
                    r"I, .+\bby this my proclamation\b)",
                    heading,
                    re.I,
                ):
                    state = "provisions"
                    body_started = True

                elif re.search(
                    r"\bhas been repealed by\b", heading, re.I
                ):
                    state = "provisions"
                    body_started = True

                elif state is None and not body_started:
                    # Opening title/authority block only.
                    if re.search(
                        r"\b(?:Act|Regulations|Bill|"
                        r"Proclamation|Order)\b",
                        heading,
                    ) or heading in {
                        "South Australia", "Queensland",
                        "Tasmania", "New South Wales",
                    }:
                        state = "metadata"

                if state:
                    collected[state].append(line)

                # Prevent inserted/replacement numbered text from being
                # mistaken for headings of the amending document.
                if body_started and re.search(
                    r"\b(?:insert|substitute)\s*:\s*$",
                    heading,
                    re.I,
                ):
                    amendment_payload = True


        main_row = {
            "doc_id": doc_id,
            "source_index": source_index,
            "source_type": source_type or None,
        }

        for category in categories:
            full_text = "\n".join(collected[category]).strip()
            full_text = re.sub(r"\n{3,}", "\n\n", full_text)

            fk_column = f"{category}_id"
            main_row[fk_column] = None

            if not full_text:
                continue

            record_id = len(tables[category])
            tables[category].append({
                fk_column: record_id,          # PK
                "doc_id": doc_id,              # FK -> main.doc_id
                "text": full_text[:max_chars],
            })
            main_row[fk_column] = record_id

        main_rows.append(main_row)

    main_columns = [
        "doc_id", "source_index", "source_type",
        *[f"{category}_id" for category in categories],
    ]
    main = pd.DataFrame(main_rows, columns=main_columns)

    for category in categories:
        main[f"{category}_id"] = main[f"{category}_id"].astype("Int64")

    result = {"main": main}
    for category in categories:
        result[category] = pd.DataFrame(
            tables[category],
            columns=[
                f"{category}_id", "doc_id", "text",
            ],
        )

    return result


def legal_tables(df):
    tables = decompose_documents(df)
    tables["main"][["jurisdiction", "date"]] = df[["jurisdiction", "date"]]
    for name, table in tables.items():
        if name != "main":
            tables[name] = table.add_prefix(f"{name}_")
    reasons = tables["reasons"]
    reasons["reasons_first"] = reasons["reasons_text"].map(
        lambda text: next((line for line in text.split("\n") if line.startswith("1")), "[EMPTY]")
    )
    return tables


def patent_tables(df):
    names = ("background", "summary", "description", "field", "definition")
    sections = {name: [] for name in names}
    main = []
    for doc_id, row in enumerate(df.itertuples(index=False)):
        title, *blocks = row.text.split("\n\n")
        headings = []
        ids = dict.fromkeys(names)
        heading = "DEFINITION"
        body = []
        # The benchmark records only sections closed by a subsequent heading.
        for block in blocks:
            if not block.isupper():
                body.append(block)
                continue
            matches = [name for name in names if name in heading.lower()]
            if matches:
                headings.append(heading)
            for name in matches:
                if ids[name] is None:
                    ids[name] = len(sections[name])
                    sections[name].append((ids[name], doc_id, "\n".join(body)[:7000]))
            heading, body = block, []
        main.append({
            "corpus_id": row.corpus_id,
            "filing_date": row.filing_date,
            "title": title,
            "sections": headings,
            **{f"{name}_id_0": value for name, value in ids.items()},
        })

    pat = pd.DataFrame(main).astype({f"{name}_id_0": "Int64" for name in names})
    tables = {"pat": pat}
    wide = pat.assign(doc_id=pat.index)
    for name, records in sections.items():
        fields = columns("patent", name)
        table = pd.DataFrame(records, columns=fields)
        tables[name] = table
        wide[fields[2]] = wide.doc_id.map(table.set_index(fields[1])[fields[2]])
    tables["patent_wide"] = wide[columns("patent", "patent_wide")]
    return tables


def download(dataset, limit=4000):
    source, split = SOURCES[dataset]
    print(f"Downloading {source} ({split})...", flush=True)
    if dataset == "bio":
        # Use the original benchmark revision and preserve test split order.
        path = hf_hub_download(
            source, f"data/{split}-00000-of-00001-2449439e9130546c.parquet",
            repo_type="dataset", revision="01a5dacdabd144a120af04931a11a99febd48432",
        )
        with pq.ParquetFile(path) as reader:
            return pd.DataFrame(next(reader.iter_batches(batch_size=limit)).to_pylist())
    files = load_dataset_builder(source).config.data_files[split]
    fs = HfFileSystem()
    rows = []
    for path in files:
        with fs.open(path, "rb") as stream:
            if path.endswith(".jsonl"):
                rows.extend(json.loads(line) for line in islice(stream, limit - len(rows)))
            elif path.endswith(".parquet"):
                # Read synchronously so no background scan outlives the remote file.
                with pq.ParquetFile(stream) as reader:
                    for batch in reader.iter_batches(batch_size=256, use_threads=False):
                        rows.extend(batch.slice(0, limit - len(rows)).to_pylist())
                        if len(rows) == limit:
                            break
            else:
                raise ValueError(f"Unsupported source file: {path}")
        if len(rows) == limit:
            break
    return pd.DataFrame(rows)


def bio_tables(frame):
    if len(frame) != 4000:
        raise ValueError("BioDEX requires 4,000 records for four 1,000-row tables")
    return {
        f"bio_{i}": frame.iloc[(i - 1) * 1000:i * 1000].add_suffix(f"_{i}")
        for i in range(1, 5)
    }


def prepare(dataset):
    frame = download(dataset)
    if frame.empty:
        raise ValueError(f"No records returned by {dataset}")
    builders = {"bio": bio_tables, "legal": legal_tables, "patent": patent_tables}
    tables = builders[dataset](frame)

    # Finish writing and checking all tables before replacing existing files.
    destination = DATA / dataset
    with TemporaryDirectory(dir=destination) as staging:
        for name, table in tables.items():
            if list(table.columns) != columns(dataset, name):
                raise ValueError(f"Unexpected columns in {dataset}/{name}: {list(table.columns)}")
            table.to_csv(Path(staging) / f"{name}.csv", index=False)
        for path in Path(staging).glob("*.csv"):
            path.replace(destination / path.name)
    print(f"{dataset}: {len(frame)} documents, {len(tables)} tables in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SOURCES, help="Prepare only this dataset")
    args = parser.parse_args()
    for dataset in ([args.dataset] if args.dataset else SOURCES):
        prepare(dataset)
