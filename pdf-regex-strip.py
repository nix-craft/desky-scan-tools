#!/usr/bin/env python3
"""pdf-regex-strip.py - list or truly redact text matching a Python regex in a PDF.

Usage:
  pdf-regex-strip.py [opts] IN.pdf OUT.pdf REGEX1 [REGEX2 ...]   # strip
  pdf-regex-strip.py --list [opts] IN.pdf REGEX1 [REGEX2 ...]    # dry run
  pdf-regex-strip.py --in-place [opts] IN.pdf REGEX1 [...]       # strip, overwrite IN
  -e PATTERN (repeatable) and -f FILE add more patterns (combined with
  positionals; with -e/-f the positional regexes are optional).

Strip mode removes the WHOLE LINE containing each match by default;
use -m/--match-only to remove just the matched characters.
-f FILE: one pattern per line, blank lines and lines starting with # ignored.
OUT must end in .pdf (otherwise it is an error, not guessed as a regex).
All patterns apply everywhere (page text, --span, metadata, --meta, --deep).

Matching is per text line by default (lines built from PyMuPDF 'rawdict'
characters, so match offsets map to exact character boxes). --span joins
all lines of a page with '\\n' so a regex can cross lines.
List mode also searches: Info dict, XMP, outline, annotations (contents,
title, subject, link URIs), form fields, page labels, embedded files,
and with --deep every decompressed stream / string object.
Never overwrites IN unless --in-place; never deletes files.
SYNC NOTE: page_lines, union, find_page_hits, and the strip step
(rewrite_page_hits) are also kept in kroppy as krop/regexstrip.py.
Matches are removed by rewriting Tj/TJ operators so only the matched
characters are dropped; apply_redactions is not used, because a
redaction box also removes other glyphs whose font bbox overlaps it.
Any change to the matching or redaction logic here MUST also be made
there, and the other way round.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
import pymupdf

def parse_pages(spec, n):
    if not spec: return list(range(n))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            a = int(a) if a else 1; b = int(b) if b else n
            out.update(range(a - 1, min(b, n)))
        else:
            out.add(int(part) - 1)
    return sorted(p for p in out if 0 <= p < n)

def page_lines(page):
    """Return list of (text, [char_rect or None], line_rect)."""
    lines = []
    d = page.get_text("rawdict", flags=pymupdf.TEXT_PRESERVE_WHITESPACE)
    for b in d["blocks"]:
        if b.get("type") != 0: continue
        for ln in b["lines"]:
            txt, boxes = [], []
            for sp in ln["spans"]:
                for ch in sp["chars"]:
                    txt.append(ch["c"]); boxes.append(pymupdf.Rect(ch["bbox"]))
            if txt:
                lines.append(("".join(txt), boxes, pymupdf.Rect(ln["bbox"])))
    return lines

def union(boxes):
    r = pymupdf.Rect()
    for b in boxes:
        if b is not None and not b.is_empty: r |= b
    return r

def find_page_hits(page, rx, span):
    """Yield dicts: text, line, rect(match), linerect."""
    lines = page_lines(page)
    hits = []
    if not span:
        for txt, boxes, lr in lines:
            for m in rx.finditer(txt):
                if m.end() == m.start(): continue
                advance = ((boxes[m.end()].x0 if m.end() < len(boxes) else boxes[m.end() - 1].x1)
                           - boxes[m.start()].x0)
                hits.append(dict(text=m.group(0), line=txt, start=m.start(), end=m.end(),
                                 advance=advance,
                                 rects=[union(boxes[m.start():m.end()])], lines=[lr]))
    else:
        joined, boxes, owner = [], [], []
        for i, (txt, bx, lr) in enumerate(lines):
            if i: joined.append("\n"); boxes.append(None); owner.append(None)
            joined.append(txt); boxes.extend(bx); owner.extend([i] * len(bx))
        s = "".join(joined)
        for m in rx.finditer(s):
            if m.end() == m.start(): continue
            idx = sorted({owner[k] for k in range(m.start(), m.end()) if owner[k] is not None})
            rects = [union([boxes[k] for k in range(m.start(), m.end()) if owner[k] == i]) for i in idx]
            hits.append(dict(text=m.group(0), line=" | ".join(lines[i][0] for i in idx),
                             start=m.start(), end=m.end(),
                             rects=rects, lines=[lines[i][2] for i in idx]))
    return hits

# ---- Content-stream rewrite (shared with pdf-regex-strip.py) ------------

_IDENT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _matmul(m1, m2):
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (a1 * a2 + c1 * b2, b1 * a2 + d1 * b2,
            a1 * c2 + c1 * d2, b1 * c2 + d1 * d2,
            a1 * e2 + c1 * f2 + e1, b1 * e2 + d1 * f2 + f1)


def _origin(ctm, tm):
    a, b, c, d, e, f = _matmul(ctm, tm)
    return e, f


def _horiz_scale(ctm, tm, font_size, tz=100.0):
    """User-space width of one text-space unit, including font size and Tz."""
    a, b, c, d, e, f = _matmul(ctm, tm)
    tm_scale = (a * a + b * b) ** 0.5
    size = font_size if font_size else 1.0
    return tm_scale * size * ((tz / 100.0) if tz else 1.0)


def _to_page_xy(page, x, y):
    p = pymupdf.Point(x, y) * page.transformation_matrix
    return p.x, p.y


def _str_bytes(obj):
    try:
        return bytes(obj)
    except Exception:
        return str(obj).encode("latin-1", errors="replace")


def _decode_text(obj):
    data = _str_bytes(obj)
    if len(data) >= 2 and data[0] == 0xFE and data[1] == 0xFF:
        return data[2:].decode("utf-16-be", errors="replace")
    if (len(data) >= 2 and len(data) % 2 == 0 and data[0] == 0
            and all(data[i] == 0 for i in range(0, min(len(data), 8), 2))):
        return data.decode("utf-16-be", errors="replace")
    return data.decode("latin-1", errors="replace")


def _is_number(item):
    if isinstance(item, (int, float)):
        return True
    try:
        from pikepdf import String
    except Exception:
        String = ()
    if isinstance(item, (bytes, str)) or (String and isinstance(item, String)):
        return False
    if "String" in type(item).__name__:
        return False
    try:
        float(item)
        return True
    except Exception:
        return False


def _page_stream_bytes(page):
    """Decompressed contents of every stream on the page, concatenated."""
    xrefs = page.get_contents() or []
    parts = []
    for xref in xrefs:
        data = page.parent.xref_stream(xref)
        if data:
            parts.append(data)
    return b"\n".join(parts)


def _parse_ops(data):
    from pikepdf import Pdf, parse_content_stream
    pdf = Pdf.new()
    stream = pdf.make_stream(data)
    ops = list(parse_content_stream(stream))
    return pdf, ops


def _walk_text_ops(ops, page):
    """Yield each text-showing operator with its origin in page (rawdict) space."""
    stack = [_IDENT]
    ctm = _IDENT
    tm = _IDENT
    leading = 0.0
    font, size, tz = "", 1.0, 100.0
    for i, (operands, op) in enumerate(ops):
        name = str(op)
        if name == "q":
            stack.append(ctm)
        elif name == "Q":
            ctm = stack.pop() if stack else _IDENT
            if not stack:
                stack = [_IDENT]
        elif name == "cm" and len(operands) >= 6:
            a, b, c, d, e, f = [float(x) for x in operands[:6]]
            ctm = _matmul(ctm, (a, b, c, d, e, f))
        elif name == "BT":
            tm = _IDENT
        elif name == "Tm" and len(operands) >= 6:
            a, b, c, d, e, f = [float(x) for x in operands[:6]]
            tm = (a, b, c, d, e, f)
        elif name in ("Td", "TD") and len(operands) >= 2:
            tx, ty = float(operands[0]), float(operands[1])
            if name == "TD":
                leading = -ty
            tm = _matmul(tm, (1, 0, 0, 1, tx, ty))
        elif name == "TL" and operands:
            leading = float(operands[0])
        elif name == "T*":
            tm = _matmul(tm, (1, 0, 0, 1, 0, -leading))
        elif name == "Tz" and operands:
            tz = float(operands[0])
        elif name == "Tf" and len(operands) >= 2:
            font, size = str(operands[0]), float(operands[1])
        elif name in ("Tj", "TJ", "'", '"'):
            if name in ("'", '"'):
                tm = _matmul(tm, (1, 0, 0, 1, 0, -leading))
            if name == "TJ":
                try:
                    seq = list(operands[0])
                except Exception:
                    seq = [operands[0]] if operands else []
                text = "".join(_decode_text(item) for item in seq if not _is_number(item))
            else:
                text = _decode_text(operands[-1] if operands else "")
            ux, uy = _origin(ctm, tm)
            px, py = _to_page_xy(page, ux, uy)
            scale = _horiz_scale(ctm, tm, size, tz)
            if scale <= 0:
                scale = 1.0
            yield dict(index=i, op=name, text=text, page_x=px, page_y=py,
                       scale=scale, font=font, size=size)


def _fmt_box(box):
    return "[%.2f,%.2f,%.2f,%.2f]" % (box[0], box[1], box[2], box[3])


def inspect_hit_ops(page, hits):
    """For each hit, the matching content-stream text operator(s), if any.

    Read-only: does not change the page. Used to log Find results.
    """
    details = []
    xrefs = page.get_contents()
    ops_info = []
    keeper = None
    if xrefs:
        data = _page_stream_bytes(page)
        try:
            keeper, ops = _parse_ops(data)
            ops_info = list(_walk_text_ops(ops, page))
        except Exception:
            ops_info = []
    for h in hits:
        boxes = h.get("rects") or []
        box = boxes[0] if boxes else h["lines"][0]
        rec = {
            "text": h["text"],
            "line": h["line"],
            "box": (box.x0, box.y0, box.x1, box.y1),
            "ops": [],
        }
        lr = h["lines"][0] if h.get("lines") else box
        for info in ops_info:
            if h["text"] not in info["text"] and h["line"] not in info["text"]:
                if not (info["text"] and info["text"] in h["line"]):
                    continue
            if not (lr.y0 - 4 <= info["page_y"] <= lr.y1 + 4):
                continue
            rec["ops"].append({
                "op": info["op"],
                "font": info["font"],
                "size": info["size"],
                "text": info["text"],
                "x": info["page_x"],
                "y": info["page_y"],
            })
        details.append(rec)
    del keeper
    return details


def _needle_and_span(info_text, hit, whole_line):
    """Return (start, end, removed_text) in info_text, or None."""
    if whole_line:
        line = hit["line"]
        if line and line in info_text:
            start = info_text.find(line)
            return start, start + len(line), line
        if info_text and (info_text in line or info_text.strip() == line.strip()):
            return 0, len(info_text), info_text
        return None
    needle = hit["text"]
    if needle and needle in info_text:
        start = info_text.find(needle)
        return start, start + len(needle), needle
    # Same length, 1 byte per char: splice by the line offsets.
    line = hit["line"]
    start, end = hit.get("start"), hit.get("end")
    if (start is not None and end is not None
            and len(info_text) == len(line) and 0 <= start < end <= len(info_text)):
        return start, end, info_text[start:end]
    return None


def rewrite_page_hits(page, hits, whole_line=False):
    """Drop only the matched characters from Tj/TJ/'/\" on this page.

    Returns a list of log records. The page's content stream is updated
    in memory; the caller saves if needed.
    """
    from pikepdf import Operator, String, Array, unparse_content_stream

    xrefs = page.get_contents()
    if not xrefs:
        return []
    data = _page_stream_bytes(page)
    try:
        keeper, ops = _parse_ops(data)
    except Exception as err:
        return [{"error": "parse failed: %s" % err}]
    used = set()
    records = []
    for h in hits:
        boxes = (h["lines"] if whole_line else h["rects"]) or []
        box = boxes[0] if boxes else None
        if box is None or box.is_empty:
            continue
        lr = h["lines"][0]
        chosen = None
        span = None
        for info in _walk_text_ops(ops, page):
            if info["index"] in used:
                continue
            if not (lr.y0 - 4 <= info["page_y"] <= lr.y1 + 4):
                continue
            span = _needle_and_span(info["text"], h, whole_line)
            if span is None:
                continue
            chosen = info
            break
        if not chosen:
            records.append({
                "error": "no matching text operator",
                "text": h.get("text"),
                "box": (box.x0, box.y0, box.x1, box.y1),
            })
            continue
        start, end, removed = span
        pre, suf = chosen["text"][:start], chosen["text"][end:]
        if whole_line:
            width = lr.x1 - lr.x0
        else:
            width = h.get("advance")
            if not width:
                width = box.x1 - box.x0
        scale = chosen["scale"] or 1.0
        tj = -1000.0 * width / scale
        items = []
        if pre:
            items.append(String(pre.encode("latin-1", errors="replace")))
        if abs(tj) > 0.01:
            items.append(round(tj, 3))
        if suf:
            items.append(String(suf.encode("latin-1", errors="replace")))
        if not items:
            items.append(String(b""))
        ops[chosen["index"]] = ([Array(items)], Operator("TJ"))
        if not pre and not suf:
            used.add(chosen["index"])
        records.append({
            "op": chosen["op"],
            "font": chosen["font"],
            "size": chosen["size"],
            "removed": removed,
            "kept": pre + suf,
            "tj": round(tj, 3),
            "box": (box.x0, box.y0, box.x1, box.y1),
            "before": chosen["text"],
            "x": chosen["page_x"],
            "y": chosen["page_y"],
        })
    new = bytes(unparse_content_stream(ops))
    del keeper
    page.parent.update_stream(xrefs[0], new)
    for xref in xrefs[1:]:
        page.parent.update_stream(xref, b"")
    return records


def fmt(r): return "(%.1f,%.1f,%.1f,%.1f)" % tuple(r)

def short(s, n=160):
    s = s.replace("\n", "\\n"); return s if len(s) <= n else s[:n] + "..."

def scan_other(doc, rxs, pages, deep):
    out = []
    for pi, rx in enumerate(rxs):
        out += [(pi,) + t for t in scan_other1(doc, rx, pages, deep)]
    return out

def scan_other1(doc, rx, pages, deep):
    """Return list of (where, value, matches)."""
    found = []
    def chk(where, val):
        if not isinstance(val, str) or not val: return
        ms = [m.group(0) for m in rx.finditer(val) if m.group(0)]
        if ms: found.append((where, val, ms))
    for k, v in (doc.metadata or {}).items(): chk("Info/%s" % k, v)
    chk("XMP metadata", doc.get_xml_metadata())
    for i, (lvl, title, pno, *_) in enumerate(doc.get_toc(simple=False)):
        chk("Outline #%d (lvl %d, p%d) title" % (i + 1, lvl, pno), title)
    for pno in pages:
        page = doc[pno]
        for a in page.annots() or []:
            for k in ("content", "title", "subject"):
                chk("p%d annot %s xref %d %s" % (pno + 1, a.type[1], a.xref, k), a.info.get(k))
        for l in page.get_links():
            chk("p%d link URI" % (pno + 1), l.get("uri"))
            chk("p%d link file" % (pno + 1), l.get("file"))
        for w in page.widgets() or []:
            chk("p%d field name" % (pno + 1), w.field_name)
            chk("p%d field '%s' value" % (pno + 1, w.field_name), str(w.field_value) if w.field_value not in (None, "") else "")
            chk("p%d field '%s' label" % (pno + 1, w.field_name), w.field_label)
    try:
        for lab in doc.get_page_labels():
            chk("Page label rule from p%d prefix" % (lab.get("startpage", 0) + 1), lab.get("prefix"))
    except Exception: pass
    for p in pages:
        chk("Page label p%d" % (p + 1), doc[p].get_label())
    for name in doc.embfile_names():
        chk("Embedded file name", name)
        try:
            info = doc.embfile_info(name)
            chk("Embedded file '%s' filename" % name, info.get("filename"))
            chk("Embedded file '%s' desc" % name, info.get("desc"))
        except Exception: pass
    if deep:
        for x in range(1, doc.xref_length()):
            try:
                chk("deep xref %d object" % x, doc.xref_object(x, compressed=False))
                if doc.xref_is_stream(x):
                    raw = doc.xref_stream(x)
                    if raw: chk("deep xref %d stream (decoded)" % x, raw.decode("latin-1"))
            except Exception: pass
    return found

def has_text(doc, pages):
    return [p for p in pages if not doc[p].get_text("text").strip()]

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("args", nargs="+", metavar="IN.pdf [OUT.pdf] REGEX")
    ap.add_argument("--list", action="store_true", help="dry run: IN.pdf REGEX... (no OUT)")
    ap.add_argument("-e", "--regex", action="append", default=[], metavar="PATTERN", help="pattern (repeatable)")
    ap.add_argument("-f", "--regex-file", action="append", default=[], metavar="FILE", help="file of patterns, one per line (# comments, blanks ignored)")
    ap.add_argument("-m", "--match-only", action="store_true", help="redact only the matched characters (default: whole line)")
    ap.add_argument("--whole-line", action="store_true", help="no-op; whole-line is now the default")
    ap.add_argument("--fill", action="store_true", help="paint redacted areas white (default: no fill box)")
    ap.add_argument("--images", choices=["none", "pixels", "remove"], default="none",
                    help="images under redactions: none (default), pixels = blank those pixels (scans), remove = drop overlapping images")
    ap.add_argument("--pages", help="page ranges, 1-based, e.g. 1,3-5,8-")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--span", action="store_true", help="match across a page's lines joined with \\n (re.MULTILINE|re.DOTALL off unless in regex)")
    ap.add_argument("--meta", action="store_true", help="strip mode: also remove matches from Info, XMP, outline titles, annotation text")
    ap.add_argument("--deep", action="store_true", help="list mode: also search decompressed streams and every object")
    ap.add_argument("--ocr", action="store_true", help="OCR pages with no text using ocrmypdf first (if installed)")
    ap.add_argument("--in-place", action="store_true", help="allow OUT to be IN (or write back to IN)")
    a = ap.parse_args()
    pats = list(a.regex)
    for fn in a.regex_file:
        with open(fn) as fh:
            pats += [l.rstrip("\n") for l in fh if l.strip() and not l.lstrip().startswith("#")]
    rest = list(a.args); inp = rest.pop(0)
    if not inp.lower().endswith(".pdf") and not os.path.isfile(inp):
        ap.error("IN %r is not a .pdf file" % inp)
    if a.list or a.in_place:
        out = inp if (a.in_place and not a.list) else None
    else:
        if not rest:
            ap.error("strip mode needs IN.pdf OUT.pdf REGEX... (use --list for a dry run)")
        out = rest.pop(0)
        if not out.lower().endswith(".pdf"):
            ap.error("OUT %r does not end in .pdf - did you mean --list IN.pdf REGEX...? "
                     "Usage: IN.pdf OUT.pdf REGEX1 [REGEX2 ...]" % out)
    pats = rest + pats
    if not pats: ap.error("no patterns given")
    whole = not a.match_only
    if out and os.path.abspath(out) == os.path.abspath(inp) and not a.in_place:
        ap.error("OUT is the same as IN; use --in-place to allow that")
    listing = a.list or out is None
    flags = re.IGNORECASE if a.ignore_case else 0
    if a.span: flags |= re.MULTILINE
    rxs = [re.compile(x, flags) for x in pats]
    print("Patterns (%s mode):" % ("whole-line" if whole else "match-only"))
    for i, x in enumerate(pats): print("  [%d] %s" % (i + 1, x))
    print()

    src, tmpdir = inp, None
    doc = pymupdf.open(src)
    pages = parse_pages(a.pages, doc.page_count)
    if a.ocr:
        empty = has_text(doc, pages)
        if empty:
            if shutil.which("ocrmypdf"):
                tmpdir = tempfile.mkdtemp(prefix="pdfrx-")
                src = os.path.join(tmpdir, "ocr.pdf")
                print("OCR: %d page(s) without text, running ocrmypdf..." % len(empty), file=sys.stderr)
                subprocess.run(["ocrmypdf", "--skip-text", "-q", inp, src], check=True)
                doc.close(); doc = pymupdf.open(src)
                if a.images == "none":
                    print("OCR: note --images none leaves the scanned pixels visible; use --images pixels", file=sys.stderr)
            else:
                print("WARNING: --ocr requested but ocrmypdf is not installed; image-only pages will have no matches", file=sys.stderr)
    else:
        empty = has_text(doc, pages)
        if empty: print("Note: %d page(s) have no extractable text (scans?) - consider --ocr" % len(empty), file=sys.stderr)

    total = 0; pcount = [0] * len(rxs); ocount = [0] * len(rxs)
    print("== Page text matches ==")
    page_hits = {}
    for p in pages:
        hits = []
        for pi, rx in enumerate(rxs):
            for h in find_page_hits(doc[p], rx, a.span):
                h["pi"] = pi; hits.append(h)
        page_hits[p] = hits
        for h in hits:
            total += 1; pcount[h["pi"]] += 1
            print("p%d  [%d] %-30r  bbox=%s\n      line: %s" % (p + 1, h["pi"] + 1, short(h["text"], 60),
                  " ".join(fmt(r) for r in h["rects"]), short(h["line"])))
    print("\n== Other places ==")
    other = scan_other(doc, rxs, pages, a.deep or listing and a.deep)
    for pi, where, val, ms in other:
        ocount[pi] += len(ms)
        print("[%d] %s: %d hit(s) %r\n      value: %s" % (pi + 1, where, len(ms), [short(m, 40) for m in ms[:5]], short(val)))
    if a.deep:
        print("  (deep hits are raw PDF syntax; text in content streams is often hex/kerned so may not match even if visible)")
    nother = sum(len(m) for *_, m in other)
    print("\nSummary: %d page-text match(es) on %d page(s); %d match(es) in %d other location(s)."
          % (total, sum(1 for h in page_hits.values() if h), nother, len(other)))
    for i in range(len(rxs)):
        print("  [%d] %d page-text, %d other  %s" % (i + 1, pcount[i], ocount[i], short(pats[i], 60)))
    if listing:
        print("(strip mode would redact %s)" % ("whole lines" if whole else "matched text only"))
        return 0
    def sub(v):
        for rx in rxs: v = rx.sub("", v)
        return v
    def srch(v): return any(rx.search(v) for rx in rxs)

    # ---- strip mode ----
    img = {"none": pymupdf.PDF_REDACT_IMAGE_NONE, "pixels": pymupdf.PDF_REDACT_IMAGE_PIXELS,
           "remove": pymupdf.PDF_REDACT_IMAGE_REMOVE}[a.images]
    fill = (1, 1, 1) if a.fill else False
    nred = 0
    for p, hits in page_hits.items():
        if not hits: continue
        recs = rewrite_page_hits(doc[p], hits, whole_line=whole)
        nred += sum(1 for r in recs if "removed" in r)
        for rec in recs:
            if rec.get("error"):
                print("  page %d: %s %r" % (p + 1, rec["error"], rec.get("text")))
            else:
                print("  page %d: removed %r from %s %r" % (
                    p + 1, rec.get("removed"), rec.get("op"), rec.get("before")))
    changed_meta = []
    if a.meta:
        md = doc.metadata or {}
        new = {k: (sub(v) if isinstance(v, str) else v) for k, v in md.items()}
        if new != md:
            doc.set_metadata({k: v for k, v in new.items() if k not in ("format", "encryption")}); changed_meta.append("Info dict")
        xmp = doc.get_xml_metadata()
        if xmp and srch(xmp):
            doc.set_xml_metadata(sub(xmp)); changed_meta.append("XMP")
        toc = doc.get_toc(simple=False); n = 0
        for e in toc:
            if srch(e[1]): e[1] = sub(e[1]); n += 1
        if n: doc.set_toc(toc); changed_meta.append("%d outline title(s)" % n)
        n = 0
        for p in pages:
            for an in doc[p].annots() or []:
                info = an.info; ch = False
                for k in ("content", "title", "subject"):
                    if info.get(k) and srch(info[k]): info[k] = sub(info[k]); ch = True
                if ch: an.set_info(info); an.update(); n += 1
        if n: changed_meta.append("%d annotation(s)" % n)
    if out == inp:
        tmp = out + ".pdfrx-tmp"
        doc.save(tmp, garbage=3, deflate=True); doc.close(); os.replace(tmp, out)
    else:
        doc.save(out, garbage=3, deflate=True); doc.close()
    print("\nChanged: %d redaction area(s)%s on %d page(s)%s -> %s"
          % (nred, " (whole lines)" if whole else " (match only)", sum(1 for h in page_hits.values() if h),
             ("; meta: " + ", ".join(changed_meta)) if changed_meta else ("; meta: nothing" if a.meta else ""), out))
    if other and not a.meta:
        print("Note: %d non-page-text hit(s) left untouched (use --meta)." % len(other))
    if tmpdir: print("OCR temp file kept at %s" % src)
    return 0

if __name__ == "__main__":
    sys.exit(main())
