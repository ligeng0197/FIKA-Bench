# Data

The redacted FIKA-Bench v1.1 release is distributed as a gated Hugging Face
dataset:

`https://huggingface.co/datasets/oking0197/FIKA-Bench/tree/main`

After access is approved, download `fika-bench-testset.zip` and extract it from
the repository root so the benchmark appears under `data/`.

Main files:

- `manifest.jsonl`: full benchmark manifest.
- `agent_manifest.jsonl`: derived compatibility manifest for OpenClaw/OpenCode.
- `taxonomy.json` / `taxonomy.tsv`: two-level category taxonomy.
- `images/`: frozen redacted images named by `testset_id`.

The v1.1 redacted set contains 311 samples: 195 public-source samples and
116 real-life samples. Dataset files are intentionally not committed to the code
repository.
