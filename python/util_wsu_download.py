"""Download the Western Sydney UAV Acoustic Localization dataset (DOI 10.26183/07nm-4p35).

Crawls the server's directory listing and mirrors it into dataset/wsu/, skipping the
360-degree videos (.mp4/.insv, ~22 GB) by default. Resumes partial files.

  python util_wsu_download.py --list                 # show what would be downloaded
  python util_wsu_download.py --only test_1          # smallest session first (~1.1 GB)
  python util_wsu_download.py                        # everything except video (~27 GB)
  python util_wsu_download.py --with-video           # include 360 video (~49 GB)

Licence: CC BY-SA 4.0. Audio stays out of git (see dataset/.gitignore).
"""
import argparse
import html.parser
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Official download link from the data record (research-data.westernsydney.edu.au);
# the Centres/ path is an older link. Tried in this order.
BASES = [
    "https://rds.westernsydney.edu.au/Institutes/MARCS/ICNS/2026/Jahir_Rodriguez/",
    "https://rds.westernsydney.edu.au/Centres/ICNS/2026/Jahir_Rodriguez/",
]
VIDEO = (".mp4", ".insv")
SKIP = (".npz",)
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DEST = os.path.normpath(os.path.join(HERE, "..", "dataset", "wsu"))
UA = {"User-Agent": "ADL-dataset-fetch/1.0"}


class Links(html.parser.HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.hrefs.append(v)


def get(url, headers=None, timeout=60):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def crawl(url, rel=""):
    """Yield (relative_path, absolute_url) for every file below url."""
    with get(url) as r:
        page = r.read().decode("utf-8", "replace")
    if "maintenance" in page.lower() and "<a" not in page.lower():
        sys.exit("Server says it is under maintenance - try again later.")
    p = Links()
    p.feed(page)
    for h in p.hrefs:
        if h.startswith(("?", "#", "/", "mailto:")) or h.startswith(".."):
            continue
        full = urllib.parse.urljoin(url, h)
        if not full.startswith(url):          # parent or external link
            continue
        name = urllib.parse.unquote(h)
        if h.endswith("/"):
            yield from crawl(full, rel + name)
        else:
            yield rel + name, full


def size_of(url):
    try:
        with get(url, timeout=30) as r:
            return int(r.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def download(url, path, expected):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if expected and have == expected:
        return "ok (already)"
    for attempt in range(5):
        try:
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with get(url, hdr, timeout=120) as r:
                mode = "ab" if have and r.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with open(path, mode) as f:
                    t0, last = time.time(), 0
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 2:
                            last = time.time()
                            pct = f"{100*have/expected:5.1f}%" if expected else f"{have>>20} MB"
                            print(f"\r    {pct}", end="", flush=True)
            print()
            if expected and have != expected:
                raise IOError(f"size {have} != {expected}")
            return "ok"
        except Exception as e:
            print(f"\n    retry {attempt+1}: {e}")
            time.sleep(5 * (attempt + 1))
            have = os.path.getsize(path) if os.path.exists(path) else 0
    return "FAILED"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=DEFAULT_DEST)
    ap.add_argument("--only", action="append", default=[],
                    help="substring filter on the path, e.g. test_1, training/Mar_18_2025, code/ (repeatable)")
    ap.add_argument("--with-video", action="store_true")
    ap.add_argument("--list", action="store_true", help="list files and sizes, download nothing")
    ap.add_argument("--base", help="server folder URL, if it differs from the defaults")
    a = ap.parse_args()

    base, err = None, []
    for b in ([a.base] if a.base else BASES):
        try:
            with get(b, timeout=30):
                base = b
                break
        except urllib.error.HTTPError as e:
            err.append(f"  {b} -> HTTP {e.code}")
        except Exception as e:
            err.append(f"  {b} -> {e}")
    if not base:
        sys.exit("The server refused or could not be reached:\n" + "\n".join(err) +
                 "\nOpen the URL in a browser. A maintenance page means try again later; "
                 "if it lists files, rerun with --base <that URL>.")
    print("using", base)
    files = []
    for rel, url in crawl(base):
        low = rel.lower()
        if low.endswith(SKIP) or (low.endswith(VIDEO) and not a.with_video):
            continue
        if a.only and not any(s in rel for s in a.only) and not rel.lower().startswith(("readme", "license")):
            continue
        files.append((rel, url))
    if not files:
        sys.exit("No files found - check the URL in a browser: " + base)

    sizes = [size_of(u) for _, u in files]
    total = sum(sizes)
    print(f"{len(files)} files, {total/1e9:.2f} GB -> {a.dest}")
    if a.list:
        for (rel, _), s in zip(files, sizes):
            print(f"  {s/1e6:10.1f} MB  {rel}")
        return
    failed = []
    for i, ((rel, url), s) in enumerate(zip(files, sizes), 1):
        print(f"[{i}/{len(files)}] {rel} ({s/1e6:.1f} MB)")
        st = download(url, os.path.join(a.dest, *rel.split("/")), s)
        if st == "FAILED":
            failed.append(rel)
    print("done" if not failed else f"{len(failed)} failed - rerun to resume:\n  " + "\n  ".join(failed))


if __name__ == "__main__":
    main()
