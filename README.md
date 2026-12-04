# Open Evals Atlas

A unified world map and local-search directory of **35,352 AI evaluations** across **20 capabilities** and **94 canonical languages**, with 16 practical benchmarking recipes — by [Renaissance Labs](https://renaissancelabs.eu/).

Companion to:
- **[Open Data Atlas](https://data.renaissancelabs.eu/)** — open AI training data & quality audits by country and language
- **[Open Labs Atlas](https://labs.renaissancelabs.eu/)** — independent open-source AI research labs
- **[Renaissance Labs Skills](https://skills.renaissancelabs.eu/)** — installable agent skills (including `benchmark-search`)

## What's inside

- **4-Pillar Capability Map** (`Trust`, `Reason`, `Act`, `Perceive`) spanning 20 capabilities (`factuality`, `grounding`, `abstention`, `safety`, `medical`, `reasoning`, `math`, `knowledge`, `science`, `coding`, `agents`, `instruction-following`, `retrieval`, `long-context`, `multilingual`, `vision`, `audio`, `video`, `robotics`, `tabular`).
- **Language × Capability Matrix** covering 94 normalized ISO 639-1 languages, cross-linked directly to [Open Data Atlas](https://data.renaissancelabs.eu/).
- **In-browser semantic search** powered by a quantized `minishlab/potion-base-8M` encoder (`dist/data/encoder.i8`, `dist/data/vectors.i8`) running in a Web Worker with zero external API calls.
- **16 practical benchmarking recipes** (`recipes.json`) + interactive **Evaluation Suite Builder** & Markdown export.

## Contributing

- **No code:** [Suggest an evaluation](https://github.com/RenaissanceLabs-EU/evals-atlas/issues/new?template=add-eval.yml) or [report a correction](https://github.com/RenaissanceLabs-EU/evals-atlas/issues/new?template=update-eval.yml).
- **Pull Request:** Edit `recipes.json` or `scripts/normalize_languages.py` and open a PR.

## Local Preview

```bash
python3 -m http.server 8847 --bind 127.0.0.1 --directory dist
```
