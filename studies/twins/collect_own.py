"""Collect the author's own writing into one text file per document.

The course asks for a final evaluation on data we collected. This builds
that set from the author's prose (PDF, DOCX, Markdown, TXT under the given
folders) and the prompts they typed in Claude Code sessions (user turns
only: tool results, hook output, system reminders and pasted blocks are
dropped). Nothing here leaves the machine; data/ is gitignored.

Out: data/eval/own/docs/<id>.txt and data/eval/own/manifest.jsonl, one row
per document: id, source, path, year (file mtime, or the last prompt's
timestamp), bytes. The mtime is when OneDrive copied the file, not when
it was written: the tagging pass dates prose from its content. Tags are added later by a separate pass.

Run: .venv/bin/python studies/twins/collect_own.py PATH... --transcripts DIR
"""

import argparse
import datetime as dt
import hashlib
import json
import re
import zipfile
from pathlib import Path

OUT = Path("data/eval/own")
MIN_BYTES = 300                  # below this a document is a stub or a scan
PROMPT_CAP = 60_000              # bytes of prompts kept per project, newest first
PASTE = re.compile(r"<pasted_content[^>]*>.*?</pasted_content[^>]*>", re.S)


def read_pdf(p):
    import pypdf
    return "\n".join((pg.extract_text() or "") for pg in pypdf.PdfReader(p).pages)


def read_docx(p):
    xml = zipfile.ZipFile(p).read("word/document.xml").decode("utf8", "replace")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


READERS = {".pdf": read_pdf, ".docx": read_docx,
           ".md": lambda p: p.read_text("utf8", "replace"),
           ".txt": lambda p: p.read_text("utf8", "replace")}


def files(paths):
    for root in map(Path, paths):
        for p in ([root] if root.is_file() else sorted(root.rglob("*"))):
            if p.is_file() and p.suffix.lower() in READERS:
                yield p


def prompts(project_dir):
    """User-typed prompts of one Claude Code project, oldest first."""
    rows = []
    for f in Path(project_dir).glob("*.jsonl"):
        for line in f.open(errors="replace"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") != "user" or r.get("isMeta"):
                continue
            c = r.get("message", {}).get("content")
            if isinstance(c, list):
                c = "\n".join(i.get("text", "") for i in c if i.get("type") == "text")
            if not isinstance(c, str):
                continue
            c = PASTE.sub("", c).strip()
            if len(c) < 20 or c.startswith("<") or c.startswith("This session is being continued"):
                continue
            rows.append((r.get("timestamp", ""), c))
    rows.sort()
    seen, out = set(), []
    for ts, c in rows:
        if c not in seen:
            seen.add(c)
            out.append((ts, c))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--transcripts", help="~/.claude/projects; -tmp* dirs (headless runs) are skipped")
    a = ap.parse_args()
    (OUT / "docs").mkdir(parents=True, exist_ok=True)
    man = []

    def keep(source, path, year, text):
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text.encode()) < MIN_BYTES:
            print(f"skip (short) {path}")
            return
        id_ = f"{source}-{hashlib.sha1(text.encode()).hexdigest()[:8]}"   # by content: copies collapse
        if any(m["id"] == id_ for m in man):
            print(f"skip (duplicate) {path}")
            return
        (OUT / "docs" / f"{id_}.txt").write_text(text)
        man.append(dict(id=id_, source=source, path=str(path), year=year, bytes=len(text.encode())))

    for p in files(a.paths):
        try:
            text = READERS[p.suffix.lower()](p)
        except Exception as e:                       # a broken file is skipped, not fatal
            print(f"skip ({type(e).__name__}) {p}")
            continue
        keep("prose", p, dt.date.fromtimestamp(p.stat().st_mtime).year, text)

    if a.transcripts:
        for d in sorted(Path(a.transcripts).iterdir()):
            if not d.is_dir() or d.name.startswith("-tmp"):
                continue
            ps, kept, size = prompts(d), [], 0
            for ts, c in reversed(ps):
                if size > PROMPT_CAP:
                    break
                kept.append(c)
                size += len(c.encode())
            if kept:
                keep("prompts", d.name, int(ps[-1][0][:4] or 0), "\n\n".join(reversed(kept)))

    (OUT / "manifest.jsonl").write_text("".join(json.dumps(m) + "\n" for m in man))
    print(f"{len(man)} documents, {sum(m['bytes'] for m in man):,} bytes")


if __name__ == "__main__":
    main()
