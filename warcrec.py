"""HTML responses of a WARC, as cc_compare.records, but a record with a broken HTTP header is skipped."""
from fastwarc.warc import ArchiveIterator, WarcRecordType
def records(path):
    out = []
    for r in ArchiveIterator(open(path, "rb"), record_types=WarcRecordType.response, parse_http=False):
        try:
            r.parse_http()
        except Exception:
            continue
        if r.http_headers is None or r.http_headers.status_code != 200 or "html" not in (r.http_content_type or "").lower():
            continue
        b = r.reader.read()
        if b:
            out.append((r.record_id.strip("<>"), r.headers.get("WARC-Target-URI", ""), b))
    return out
