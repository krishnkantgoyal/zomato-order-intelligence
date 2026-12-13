"""Small helpers shared by the scripts: print tables in Markdown and hash files."""
import hashlib

import pandas as pd


def md_table(df, digits=4, index=False):
    """Return a DataFrame as a Markdown table string (floats rounded to `digits`)."""
    if index:
        df = df.rename_axis(df.index.name or "").reset_index()
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "---|" * len(df.columns)
    lines = [header, sep]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def show(title, df, digits=4, index=False):
    """Print a heading and a Markdown table, ready to paste into a report."""
    print(f"\n### {title}\n")
    print(md_table(df, digits=digits, index=index))


def sha256_of(path):
    """SHA-256 hash of a file, as a 64-character hex string."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
