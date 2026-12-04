"""Read GrandTour missions from Hugging Face: remote byte ranges, tar members, and zarr arrays stored in tars.

The GrandTour zarr groups ship as plain (uncompressed) tar files, one per topic, holding a zarr v2 group whose
chunks are blosc-compressed. Nothing is extracted: a local tar is indexed once by walking its 512-byte headers,
and chunks are read with a seek. The same code walks a remote tar with HTTP range requests, so single chunks can
be fetched from a 1.5 GB tar without downloading it.

Layout under DATA (default ./data, override with BEAMCHECK_DATA):

    data/<mission>/data/<topic>.tar        whole topic tars
    data/<mission>/parts/<topic>/<member>   single members of a topic tar (partial downloads)
    data/<mission>/metadata/<topic>.yaml    sensor frame and extrinsics
"""
import json
import os
import tarfile
import time
import urllib.request
from pathlib import Path

import numcodecs
import numpy as np
import yaml

DATA = Path(os.environ.get("BEAMCHECK_DATA", Path(__file__).resolve().parents[1] / "data"))
HF = "https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/main"

HEAP_1 = "2024-11-14-13-45-37"
MISSIONS = {"HEAP-1": HEAP_1, "LEICA-1": "2024-11-25-14-57-08", "ALB-3": "2024-11-15-12-06-03"}


# ---------------------------------------------------------------- remote access

def fetch(url, start, end, retries=4):
    """Bytes start..end (inclusive) of the file at url."""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise OSError(f"server ignored the Range header (HTTP {r.status})")
                return r.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def download(url, dest, start=0, end=None, step=32 << 20):
    """Stream bytes start..end of url into dest (whole file when end is None). Resumes a partial file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if end is None:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            end = int(r.headers["Content-Length"]) - 1
    total = end - start + 1
    tmp = dest.with_suffix(dest.suffix + ".part")
    have = tmp.stat().st_size if tmp.exists() else 0
    with open(tmp, "ab") as f:
        for a in range(start + have, end + 1, step):
            f.write(fetch(url, a, min(a + step, end + 1) - 1))
    if tmp.stat().st_size != total:
        raise OSError(f"{dest.name}: got {tmp.stat().st_size} bytes, expected {total}")
    tmp.rename(dest)
    return total


def walk_remote_tar(url):
    """{member name: (data offset, size)} of a remote tar, one 512-byte range request per member."""
    found, off = {}, 0
    while True:
        block = fetch(url, off, off + 511)
        if len(block) < 512 or not block.strip(b"\0"):
            return found
        info = tarfile.TarInfo.frombuf(block, tarfile.ENCODING, "surrogateescape")
        if info.isreg():
            found[info.name] = (off + 512, info.size)
        off += 512 + ((info.size + 511) // 512) * 512


def topic_url(mission, topic):
    return f"{HF}/{mission}/data/{topic}.tar"


# ---------------------------------------------------------------- stores

class TarStore:
    """Members of a local, uncompressed tar, read by offset."""

    def __init__(self, path):
        self.path = Path(path)
        self.index = {}
        with tarfile.open(self.path) as tar:
            for m in tar:
                if m.isreg():
                    self.index[m.name] = (m.offset_data, m.size)

    def get(self, key):
        off, size = self.index[key]
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(size)

    def __contains__(self, key):
        return key in self.index


class DirStore:
    """Tar members saved one file each (partial downloads); member paths are kept as directories."""

    def __init__(self, root):
        self.root = Path(root)

    def get(self, key):
        return (self.root / key).read_bytes()

    def __contains__(self, key):
        return (self.root / key).is_file()


class ZArray:
    """A zarr v2 array inside a store. Reads whole chunks along axis 0 and caches the last one."""

    def __init__(self, store, path):
        self.store, self.path = store, path
        meta = json.loads(store.get(f"{path}/.zarray"))
        self.shape = tuple(meta["shape"])
        self.chunks = tuple(meta["chunks"])
        self.dtype = np.dtype(meta["dtype"])
        self.codec = numcodecs.get_codec(meta["compressor"])
        self.fill = meta["fill_value"]
        self._cache = (None, None)

    def __len__(self):
        return self.shape[0]

    def _chunk(self, i):
        if self._cache[0] == i:
            return self._cache[1]
        key = f"{self.path}/" + ".".join([str(i)] + ["0"] * (len(self.shape) - 1))
        full = (self.chunks[0],) + self.shape[1:]
        if key in self.store:
            raw = self.codec.decode(self.store.get(key))
            a = np.frombuffer(raw, self.dtype)[: int(np.prod(full))].reshape(full)
        else:
            raise KeyError(f"chunk {key} is not downloaded")
        self._cache = (i, a)
        return a

    def rows(self, start, stop=None):
        """Rows start..stop-1 along axis 0 (one row when stop is None, without the leading axis)."""
        one = stop is None
        stop = start + 1 if one else min(stop, self.shape[0])
        c = self.chunks[0]
        if any(s != cs for s, cs in zip(self.shape[1:], self.chunks[1:])):
            raise NotImplementedError("only arrays chunked along axis 0 are supported")
        parts = []
        for i in range(start // c, (stop - 1) // c + 1):
            a = self._chunk(i)
            lo, hi = max(start - i * c, 0), min(stop - i * c, c)
            parts.append(a[lo:hi])
        out = np.concatenate(parts) if len(parts) > 1 else parts[0]
        return out[0] if one else out

    def all(self):
        return self.rows(0, self.shape[0])

    def has_rows(self, start, stop):
        c = self.chunks[0]
        keys = [f"{self.path}/" + ".".join([str(i)] + ["0"] * (len(self.shape) - 1))
                for i in range(start // c, (stop - 1) // c + 1)]
        return all(k in self.store for k in keys)


# ---------------------------------------------------------------- missions

def mission_dir(mission):
    return DATA / mission


def topic_store(mission, topic):
    """The local store for a topic: the whole tar if downloaded, else the partial member directory."""
    tar = mission_dir(mission) / "data" / f"{topic}.tar"
    if tar.exists():
        return TarStore(tar)
    parts = mission_dir(mission) / "parts" / topic
    if parts.exists():
        return DirStore(parts)
    raise FileNotFoundError(f"{topic} of {mission} is not downloaded; run scripts/download_data.py")


def array(mission, topic, name, group=None):
    return ZArray(topic_store(mission, topic), f"{group or topic}/{name}")


def metadata(mission, topic):
    with open(mission_dir(mission) / "metadata" / f"{topic}.yaml") as f:
        return yaml.safe_load(f)
