# Paper figure scripts

Python scripts under `fig*/` build publication figures. Install dependencies (`pip install -r ../requirements.txt` from this folder’s parent or use a project venv).

[`../tools/extract_compact_data.py`](../tools/extract_compact_data.py) writes compact `.npz`
bundles under `../data/` from full sweep `transport` directories (pass
`--fan-transport-dir` and `--dogleg-transport-dir` pointing at your
`results/.../data/transport` paths).
