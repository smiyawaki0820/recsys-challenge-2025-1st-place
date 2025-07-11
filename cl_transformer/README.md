# Supervised Contrastive Learning Transformer

## Environment Requirements

- a2-highgpu-1g
  - OS: Debian GNU/Linux 11 (bullseye), x86_64
  - GPU: NVIDIA A100-SXM4-40GB (CUDA 12.4+)
  - CPU: Intel(R) Xeon(R) CPU @ 2.20GHz (6 cores, 12 threads)
  - Memory: 83GB RAM
  - Docker & Docker Compose

## Setup and Execution

Run the following commands step-by-step:

setup
```bash
docker compose up -d
```

competition data download and preprocess
```bash
./download_competition_data.sh
docker compose exec cl_transformer python -m scripts.preprocess_events
```

create relevant clients probability file
```bash
docker compose exec cl_transformer python -m scripts.create_relevant_proba
```

create embeddings
```bash
docker compose exec cl_transformer python -m scripts.create_embeddings mode=submission
```

create embeddings by trained-model to train stacking
```bash
docker compose exec cl_transformer python -m scripts.create_embeddings mode=local_by_submission_model
```
