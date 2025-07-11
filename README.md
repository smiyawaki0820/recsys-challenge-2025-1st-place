# recsys2025-rec2

## single-model solution

Following instructions of each directories.
```
feature_engineering/
mtl_transformer/
cl_transformer/
```

## stacking solution (final solution)

Run all single-model solutions to create embeddings.
```
feature_engineering/
mtl_transformer/
cl_transformer/
```

Copy these outputs to prepare stacking pipeline.
```bash
# feature_engineering
cp feature_engineering/result/feature_engineering/embeddings.zip stacking/data/embeddings/local/313038_local.zip
cp feature_engineering/result/submission_feature_engineering/embeddings.zip stacking/data/embeddings/submit/313038.zip

# mtl_transformer
cp mtl_transformer/results/local_embeddings/rintaro.zip stacking/data/embeddings/local/rintaro.zip
cp mtl_transformer/results/sub_embeddings/rintaro.zip stacking/data/embeddings/submit/rintaro.zip

# cl_transformer
cp cl_transformer/output/create_embeddings/local_by_submission_model/embeddings.zip stacking/data/embeddings/local/v4001_local_embeddings_by_sub_model.zip
cp cl_transformer/output/create_embeddings/submission/embeddings.zip stacking/data/embeddings/submit/v4001_sub_embeddings.zip
```

Adter that, following instructions of stacking directory.
```
stacking/
```
