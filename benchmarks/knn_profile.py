"""Prepare explicit, checksum-verified image inputs for the opt-in Rust profiler.

Run in the reference environment pinned in benchmarks/requirements.txt.
This prepares data and independent labels; all Rust measurements run separately.
"""
import gzip
import hashlib
import os
from pathlib import Path
import re
import struct
import sys
import urllib.request

import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits


def write(destination, name, train, labels, queries, truth):
    path = destination / (name + ".bin")
    with path.open("wb") as output:
        output.write(b"KNNPROF1")
        output.write(struct.pack("<QQQ", len(train), len(queries), train.shape[1]))
        for values, dtype in [(train, "<f8"), (queries, "<f8"),
                              (labels, "<u8"), (truth, "<u8")]:
            np.asarray(values, dtype=dtype).tofile(output)
    with threadpool_limits(limits=1):
        model = KNeighborsClassifier(n_neighbors=5, algorithm="brute", n_jobs=1).fit(train, labels)
        predicted = model.predict(queries)
    np.asarray(predicted, dtype="<u8").tofile(str(path) + ".sklearn")
    print(f"INPUT {name} sha256={hashlib.sha256(path.read_bytes()).hexdigest()} "
          f"train={train.shape} queries={queries.shape} sklearn={sklearn.__version__} "
          f"numpy={np.__version__} sklearn_correct={np.sum(predicted == truth)}", flush=True)


def images(destination):
    # Reuse the repository's pinned URLs, lengths, and checksums rather than
    # introducing a second independent dataset manifest.
    manifest = Path("benchmarks/src/cache.rs").read_text()
    section = manifest.split("pub const MNIST:", 1)[1].split("pub const FASHION:", 1)[0]
    assets = re.findall(r'url: "([^"]+)",\s*bytes: ([\d_]+),\s*sha256: "([0-9a-f]+)"', section)
    assert len(assets) == 4
    arrays = []
    for url, size, digest in assets:
        packed = urllib.request.urlopen(url, timeout=120).read()
        assert len(packed) == int(size.replace("_", ""))
        assert hashlib.sha256(packed).hexdigest() == digest
        raw = gzip.decompress(packed)
        magic, count = struct.unpack(">II", raw[:8])
        if magic == 2051:
            assert struct.unpack(">II", raw[8:16]) == (28, 28)
            assert len(raw) == 16 + count * 784
            arrays.append(np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, 784))
        else:
            assert magic == 2049 and len(raw) == 8 + count
            arrays.append(np.frombuffer(raw, dtype=np.uint8, offset=8))
    train, labels, queries, truth = arrays
    assert train.shape == (60000, 784) and queries.shape == (10000, 784)
    # Full training set, a fixed prefix of 257 held-out queries (includes a
    # one-row panel tail). This is a profiling subset, not full-test accuracy.
    write(destination, "mnist", train.astype(np.float64) / 255, labels,
          queries[:257].astype(np.float64) / 255, truth[:257])


if __name__ == "__main__":
    destination = Path(sys.argv[1])
    destination.mkdir(parents=True, exist_ok=True)
    digits = load_digits()
    write(destination, "digits", digits.data[:1437], digits.target[:1437],
          digits.data[1437:], digits.target[1437:])
    if "--mnist" in sys.argv[2:]:
        images(destination)
