# Stacking Ensemble
## download competition data
```
cd stacking/data
curl -O https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz
mkdir -p ubc_data
tar -xzvf ubc_data.tar.gz -C ubc_data
rm ubc_data.tar.gz
```

## competition official repository
Stacking pipeline utilizes some of official repo outputs.
So, before running stacking script, you need to run official repo data splitting and baseline embedding.

### clone
```
cd stacking
git clone https://github.com/Synerise/recsys2025.git
```
### data splitting
```
cd stacking/recsys2025
uv run -m data_utils.split_data --challenge-data-dir ../data/ubc_data
```
### baseline embedding
```
cd stacking/recsys2025
uv run -m baseline.aggregated_features_baseline.create_embeddings \
  --data-dir ../data/ubc_data \
  --embeddings-dir ../data/baseline
```


## stacking
```
cd stacking
uv pip install -e .
```

```
uv run -m run.stacking
```

## embedding evaluation
There is leak in our pipeline for local evaluation, so the result is approximate results.
Embedding for submission is validate and has no leak.

```
cd recsys2025
EMBEDDING_DIR="../data/outputs/stacking/local"
uv run -m training_pipeline.train \
  --data-dir ../data/ubc_data \
  --embeddings-dir $EMBEDDING_DIR \
  --tasks churn propensity_category propensity_sku \
  --log-name first_run \
  --devices auto \
  --disable-relevant-clients-check \
  --score-dir $EMBEDDING_DIR \
  --accelerator cpu
```
