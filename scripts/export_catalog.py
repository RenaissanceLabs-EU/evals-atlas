#!/usr/bin/env python3
"""Build a browser-local catalog and quantized static embedding index.

Run with the same numpy/model2vec environment as the benchmark skill. No dataset
examples, API credentials or user queries are included in the exported assets.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from model2vec import StaticModel

PROJECT = Path(__file__).resolve().parents[1]
SKILL = PROJECT.parent / "skills" / "benchmark-search"
sys.path.insert(0, str(SKILL / "scripts"))
import benchmarks
from retrieval_intent import PATTERNS, WEIGHTS, infer_evaluation


def write_json(path, data, compress=False):
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, mtime=0) if compress else raw)
    return len(raw)


def quantize(matrix):
    maximum = np.maximum(np.max(np.abs(matrix), axis=1), 1e-12)
    scales = maximum / 127
    quantized = np.clip(np.rint(matrix / scales[:, None]), -127, 127).astype(np.int8)
    return quantized, scales.astype("<f4")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/tmp/benchmark-browser-model")
    args = parser.parse_args()
    out = PROJECT / "dist" / "data"
    out.mkdir(parents=True, exist_ok=True)
    con = benchmarks.ensure(SKILL / "benchmarks.db")
    rows = [json.loads(row[0]) for row in con.execute("SELECT record FROM benchmarks ORDER BY rid")]
    sources = benchmarks.stats(con)["sources"]
    recipes = json.loads((PROJECT / "recipes.json").read_text())
    compact, shards, texts = [], [[] for _ in range(64)], []
    names = {}
    source_order = {s: i for i, s in enumerate(["renaissance-curated", "inspect", "lm-eval", "lmms-eval", "mteb", "benchmarks-ml", "helm", "opencompass", "papers-with-code"])}
    for i, r in enumerate(rows):
        ev = infer_evaluation(r)
        item = {"id": r["id"], "name": r["name"], "description": r.get("description", "")[:420], "source": r["source"], "kind": r["kind"], "domains": r.get("domains", []), "languages": r.get("languages", []), "modalities": r.get("modalities", []), "metrics": r.get("metrics", [])[:4], "tasks": r.get("tasks", [])[:5], "family": ev.get("family") or r.get("family_hint") or r["name"], "capabilities": ev.get("capabilities", []), "target": ev.get("target"), "purposeBasis": ev.get("basis", "unknown"), "uses": ev.get("use_cases", []), "sourceUrl": r["source_url"], "links": r.get("links", [])[:3], "papers": r.get("paper_urls", [])[:3], "runner": bool(r.get("commands")), "license": r.get("dataset_license"), "secondary": bool(r.get("source_is_secondary")), "shard": i % 64, "year": r.get("protocol", {}).get("catalog_declared_year"), "catalogs": r.get("catalog_memberships", [])}
        compact.append(item)
        shards[i % 64].append(r)
        names.setdefault(benchmarks.norm(r["name"]), []).append(i)
        texts.append(" | ".join([r["name"], item["description"], " ".join(item["tasks"]), " ".join(item["domains"]), " ".join(item["capabilities"]), " ".join(item["uses"])]))
    for recipe in recipes:
        resolved = []
        for choice in recipe.pop("benchmark_names"):
            candidates = names.get(benchmarks.norm(choice), [])
            if not candidates:
                # Short task aliases allow names like "HumanEval+" to resolve without
                # conflating all variants of the broader benchmark family.
                raise ValueError("Recipe benchmark not found in catalog: " + choice)
            index = min(candidates, key=lambda i: (source_order.get(rows[i]["source"], 99), bool(rows[i].get("protocol", {}).get("superseded_by")), len(rows[i]["id"])))
            resolved.append(index)
        recipe["benchmark_indices"] = resolved
        recipe["sources"] = list(dict.fromkeys(url for i in resolved for url in (rows[i].get("paper_urls", []) + rows[i].get("links", [])[:1] + [rows[i]["source_url"]])))
        texts.append(" | ".join([recipe["title"], recipe["question"], recipe["summary"], " ".join(recipe["capabilities"]), " ".join(recipe["keywords"])]))
    model = StaticModel.from_pretrained(args.model)
    if model.token_mapping is not None or model.weights is not None:
        raise ValueError("Export requires an unquantized static embedding table")
    dim = model.embedding.shape[1]
    embeddings = np.concatenate([model.encode(texts[start:start + 256]) for start in range(0, len(texts), 256)]).astype(np.float32)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12)
    vectors, _ = quantize(embeddings)
    norms = (1 / np.maximum(np.linalg.norm(vectors.astype(np.float32), axis=1), 1e-12)).astype("<f4")
    tokens, scales = quantize(np.asarray(model.embedding, dtype=np.float32))
    binary_assets = {"vectors.i8": vectors.tobytes(), "vector-norms.f32": norms.tobytes(), "encoder.i8": tokens.tobytes(), "encoder-scales.f32": scales.tobytes()}
    for name, blob in binary_assets.items():
        (out / name).write_bytes(gzip.compress(blob, mtime=0))
    tokenizer = json.loads(model.tokenizer.to_str())
    write_json(out / "tokenizer.json.gz", tokenizer, True)
    write_json(out / "catalog.json.gz", compact, True)
    write_json(out / "recipes.json", recipes)
    for i, shard in enumerate(shards):
        write_json(out / "details" / (str(i) + ".json.gz"), shard, True)
    # Reference embeddings exercise the browser encoder independently of ranking.
    samples = ["hallucinations and unsupported claims", "When should my model say I do not know?", "document retrieval and reranking", "Swedish frågor och svar", "Café, naïve punctuation!", "", "测试中文", "code: x += 2"]
    expected = model.encode(samples).astype(np.float32)
    expected /= np.maximum(np.linalg.norm(expected, axis=1, keepdims=True), 1e-12)
    write_json(PROJECT / "tests" / "encoder-fixtures.json", {"queries": samples, "vectors": expected.tolist(), "token_ids": [e.ids for e in model.tokenizer.encode_batch(samples, add_special_tokens=False)]})
    domain_counts = Counter(domain for r in compact for domain in r["domains"])
    language_counts = Counter(code for r in compact for code in r["languages"])
    assets = {name: {"bytes": (out / name).stat().st_size, "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()} for name in binary_assets}
    assets.update({name: {"bytes": (out / name).stat().st_size, "sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()} for name in ["catalog.json.gz", "tokenizer.json.gz", "recipes.json"]})
    version = hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {"version": version, "count": len(compact), "dimensions": int(dim), "vectorRows": len(texts), "vocabulary": len(model.tokens), "encoderModel": "minishlab/potion-base-8M", "encoderLanguage": "English retrieval; language filters cover multilingual benchmarks", "snapshot": "2026-11-30", "domainCounts": dict(domain_counts), "languageCounts": dict(language_counts), "kindCounts": dict(Counter(r["kind"] for r in compact)), "sourceCounts": dict(Counter(r["source"] for r in compact)), "sources": sources, "assets": assets, "patterns": PATTERNS, "weights": WEIGHTS, "semanticBytes": sum(v["bytes"] for k, v in assets.items() if k != "catalog.json.gz"), "limitations": "Records include configurations, datasets and suites; counts do not represent unique benchmark families or worldwide completeness. Recipe recommendations are editorial and retrieval scores are not calibrated probabilities."}
    write_json(out / "manifest.json", manifest)
    print(json.dumps({"records": len(compact), "recipes": len(recipes), "dimensions": dim, "version": version, "semantic_download_mb": round(manifest["semanticBytes"] / 1e6, 2), "catalog_download_mb": round(assets["catalog.json.gz"]["bytes"] / 1e6, 2)}, indent=2))


if __name__ == "__main__":
    main()
