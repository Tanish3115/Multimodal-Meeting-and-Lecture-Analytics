"""Prepare CC BY 4.0 Mini LibriSpeech without unpacking arbitrary archive paths."""
import argparse
import hashlib
import json
import re
import subprocess
import tarfile
from collections import defaultdict
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/asr"
URL = "https://openslr.elda.org/resources/31/train-clean-5.tar.gz"
MD5 = "5df7d4e78065366204ca6845bb08f490"


def save(path, payload):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    archive = DATA / "mini.part"
    complete=False
    if archive.exists():
        with archive.open("rb") as source:
            complete=hashlib.file_digest(source,"md5").hexdigest()==MD5
    if not complete:
        subprocess.run(["curl", "-fL", "--retry", "2", "--max-filesize", "365000000",
                        "-C", "-", "-o", str(archive), URL], check=True)
    with archive.open("rb") as src:
        if hashlib.file_digest(src, "md5").hexdigest() != MD5:
            raise ValueError("Archive checksum differs from OpenSLR; reacquire the partial file")
    labels, books, files = {}, {}, {}
    audio = DATA / "flac"
    audio.mkdir(exist_ok=True)
    with tarfile.open(archive, "r|gz") as tar:
        for item in tar:
            if not item.isfile():
                continue
            name = Path(item.name).name
            if re.fullmatch(r"\d+-\d+-\d+\.flac", name):
                dest = audio / name
                if not dest.exists() or dest.stat().st_size != item.size:
                    tmp = dest.with_suffix(".tmp")
                    tmp.write_bytes(tar.extractfile(item).read())
                    tmp.replace(dest)
                files[dest.stem] = dest
            elif name.endswith(".trans.txt"):
                for line in tar.extractfile(item).read().decode().splitlines():
                    key, txt = line.split(" ", 1)
                    labels[key] = txt
            elif name.upper() == "CHAPTERS.TXT":
                for line in tar.extractfile(item).read().decode().splitlines():
                    if not line.strip() or line.startswith(";"):
                        continue
                    fields = [s.strip() for s in line.split("|")]
                    books[fields[0]] = fields[5] or ("project-"+fields[4])
    if not books or set(files) != set(labels):
        raise ValueError("Missing chapter metadata or unpaired recordings")
    # Connected components prevent a shared book or speaker crossing partitions.
    parent = {}
    def group(x):
        parent.setdefault(x, x)
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    rows = []
    for key, path in sorted(files.items()):
        speaker, chapter, _ = key.split("-")
        book = books[chapter]
        parent[group("s"+speaker)] = group("b"+book)
        info = sf.info(path)
        if info.channels != 1 or info.samplerate != 16000 or not labels[key].strip():
            raise ValueError(key)
        rows.append(dict(id=key, path=path.relative_to(DATA).as_posix(), speaker=speaker, book=book,
                         text=labels[key], duration=info.duration, language="en"))
    components = defaultdict(list)
    for row in rows:
        components[group("s"+row["speaker"])].append(row)
    ordered = sorted(components, key=lambda k: hashlib.sha256(k.encode()).digest())
    if len(ordered) < 3:
        raise ValueError("Not enough independent groups")
    counts = {}
    for n, k in enumerate(ordered):
        split = ["validation", "test"][n] if n < 2 else "train"
        for row in components[k]:
            row["split"] = split
        counts[split] = counts.get(split, 0) + len(components[k])
    save(DATA / "manifest.json", rows)
    save(DATA / "source.json", dict(source=URL, md5=MD5, license="CC BY 4.0", corpus="Mini LibriSpeech",
                                     groups=len(ordered), utterances=counts))
    print(counts, flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
