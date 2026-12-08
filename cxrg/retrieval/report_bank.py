import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import faiss
import numpy as np
import torch
from torch.nn.functional import normalize


# Conservative English Findings rules. Drop explicit longitudinal claims in external examples.
COMPARISON = re.compile(
    r"\b(unchanged|stable|stability|interval|previous(?:ly)?|prior|new(?:ly)?|again|"
    r"compar(?:ed|ison)|improv(?:ed|ement|ing)|wors(?:e|ened|ening)|increas(?:ed|ing)|"
    r"decreas(?:ed|ing)|resolv(?:ed|ing)|resolution|persist(?:s|ent)|redemonstrat\w*)\b", re.I)


def sentences(text, cap):
    # A dot between digits does not end a sentence (e.g. 1.2 cm).
    pieces = re.split(r"(?<!\d)\.(?=\s|$)|(?<=\d)\.(?!\d)|[!?;\n]+", text)
    eligible = (s.strip() for s in pieces if s.strip() and not COMPARISON.search(s))
    return list(dict.fromkeys(eligible))[:cap]


def redundancy_key(text):
    # Preserve polarity, side, anatomical location, numerical values and word order.
    # Only conservative lexical equivalences are merged.
    text = re.sub(r"\bcardiac enlargement\b", "cardiomegaly", text.casefold())
    text = re.sub(r"\b(left|right)[ -]sided\b", r"\1", text)
    return " ".join(text.strip(" .").split())


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def build_bank(destination, records, encoder, dim, cap, batch_size, stage1_hash):
    """records are unique training studies (patient, study, findings). Publish atomically."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f"Index directory must be empty: {destination}")
    docs, texts, unique = [], [], {}
    for patient, study, report in records:
        ids = []
        for sentence in sentences(report, cap):
            if sentence not in unique:
                unique[sentence] = len(texts)
                texts.append(sentence)
            ids.append(unique[sentence])
        if ids:
            docs.append(dict(patient=patient, study=study, sentences=ids, report=report))
    if not docs:
        raise ValueError("No training reports contain eligible sentences")
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp) / "bank"
        work.mkdir()
        index = faiss.IndexFlatIP(dim)
        for start in range(0, len(docs), batch_size):
            reports = [d["report"] for d in docs[start:start+batch_size]]
            vectors = normalize(encoder(reports).float(), dim=-1)
            index.add(np.ascontiguousarray(vectors.cpu().numpy(), dtype=np.float32))
        # Write the serialized bytes through Python to support Unicode paths on Windows.
        faiss.serialize_index(index).tofile(work / "reports.faiss")
        vectors = np.lib.format.open_memmap(work / "sentences.npy", mode="w+", dtype="float16",
                                            shape=(len(texts), dim))
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start+batch_size]
            vectors[start:start+len(batch)] = encoder(batch).float().cpu().numpy()
        vectors.flush()
        del vectors
        meta = dict(version=1, stage1_sha256=stage1_hash, keys=[redundancy_key(s) for s in texts],
                    docs=[{k:v for k,v in d.items() if k != "report"} for d in docs])
        (work / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        if destination.is_dir():
            destination.rmdir()  # Only an empty directory can be replaced.
        os.rename(work, destination)


class ReportBank:
    def __init__(self, directory, stage1_hash):
        directory = Path(directory)
        meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        if meta["version"] != 1 or meta["stage1_sha256"] != stage1_hash:
            raise ValueError("Index and stage-one checkpoint differ; rebuild the index")
        self.docs = meta["docs"]
        self.keys = meta["keys"]
        self.vectors = np.load(directory / "sentences.npy", mmap_mode="r")
        self.index = faiss.deserialize_index(np.fromfile(directory / "reports.faiss", dtype="uint8"))
        if self.index.ntotal != len(self.docs) or self.vectors.shape != (len(self.keys), self.index.d):
            raise ValueError("Inconsistent report bank")

    def close(self):
        # Release the memory-mapped file even while Lightning still references its module.
        self.vectors = None

    @torch.no_grad()
    def retrieve(self, queries, patients, k):
        queries = normalize(queries.detach().float(), dim=-1).cpu().numpy()
        results = []
        for query, patient in zip(queries, patients):
            count = min(self.index.ntotal, max(k*2, 8))
            while True:
                _, indices = self.index.search(np.ascontiguousarray(query[None]), count)
                eligible = [self.docs[i] for i in indices[0] if self.docs[i]["patient"] != patient]
                if len(eligible) >= k or count == self.index.ntotal:
                    break
                count = min(self.index.ntotal, 2*count)
            entries = []
            for doc in eligible[:k]:
                # A sentence ID represents exact text. Keep its first occurrence per report.
                ids = list(dict.fromkeys(doc["sentences"]))
                entries.append((torch.from_numpy(self.vectors[ids]), [self.keys[i] for i in ids]))
            results.append(entries)
        return results
