"""Chunk documents into ~150-word passages with a 30-word overlap, splitting on paragraph and sentence boundaries.
Wikipedia section headings are kept as a prefix ("Title > Section") so each chunk knows where it came from."""
import json, re, sys

TARGET, OVERLAP, MIN_WORDS = 150, 30, 40
MAX_CHUNKS_WIKI = 5   # CPU budget: embedding 60k chunks on 2 cores takes about an hour, so keep the first 5 per article
SENT = re.compile(r"(?<=[.!?؟])\s+")
HEAD = re.compile(r"^=+\s*(.+?)\s*=+$")
SKIP_SECTIONS = {"references", "external links", "see also", "further reading", "notes", "sources", "bibliography",
                 "المراجع", "وصلات خارجية", "انظر أيضا", "انظر أيضاً", "مصادر", "هوامش", "ملاحظات", "قراءة إضافية"}

def sections(text):
    sec, buf, skip = "", [], False
    for line in text.split("\n"):
        m = HEAD.match(line.strip())
        if m:
            if buf and not skip: yield sec, " ".join(buf)
            buf, sec = [], m.group(1)
            skip = sec.lower() in SKIP_SECTIONS
        elif line.strip():
            buf.append(line.strip())
    if buf and not skip: yield sec, " ".join(buf)

def windows(text):
    sents = [s for s in SENT.split(text) if s.strip()]
    cur, n = [], 0
    for s in sents:
        w = len(s.split())
        if n + w > TARGET and n >= MIN_WORDS:
            yield " ".join(cur)
            keep, k = [], 0
            for t in reversed(cur):          # carry the last ~OVERLAP words into the next chunk
                k += len(t.split()); keep.insert(0, t)
                if k >= OVERLAP: break
            cur, n = keep, sum(len(t.split()) for t in keep)
        cur.append(s); n += w
    if n >= MIN_WORDS: yield " ".join(cur)

MAX_CHUNKS = 5  # first sections carry the defining content; keeps the corpus small


def chunk_document(title: str, text: str) -> list[dict]:
    """One article -> a few chunks titled 'Title > Section'."""
    out, made = [], 0
    for sec, body in sections(text):
        for w in windows(body):
            if made >= MAX_CHUNKS:
                return out
            made += 1
            head = title + (f" > {sec}" if sec else "")
            out.append({"title": head, "section": sec, "text": f"{head}. {w}"})
    return out

