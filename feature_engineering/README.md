# Feature Engineering
This code is based on the [Official Baseline](https://github.com/Synerise/recsys2025).

## Data Preparation
- Please execute the following commands in the `input` directory:
```
$ wget https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz
$ mkdir -p ubc_data
$ tar -xzvf ubc_data.tar.gz -C ubc_data
$ python -m data_utils.split_data --challenge-data-dir ../input/ubc_data/
```
- After running the above commands, your directory structure should look like this:
```
/input/
├── ubc_data/
│   ├── target/
│   │   ├── validation_target.parquet (8.9MB)
│   │   ├── train_target.parquet (9.0MB)
│   │   ├── active_clients.npy (5.7MB)
│   │   ├── popularity_propensity_sku.npy (928B)
│   │   ├── propensity_sku.npy (928B)
│   │   ├── popularity_propensity_category.npy (928B)
│   │   └── propensity_category.npy (928B)
│   ├── input/
│   │   ├── search_query.parquet (232MB)
│   │   ├── page_visit.parquet (875MB)
│   │   ├── remove_from_cart.parquet (18MB)
│   │   ├── add_to_cart.parquet (50MB)
│   │   ├── product_buy.parquet (17MB)
│   │   └── relevant_clients.npy (7.6MB)
│   ├── add_to_cart.parquet (66MB)
│   ├── product_buy.parquet (22MB)
│   ├── LICENSE (227B)
│   ├── remove_from_cart.parquet (24MB)
│   ├── product_properties.parquet (54MB)
│   ├── page_visit.parquet (1.1GB)
│   └── search_query.parquet (296MB)
└── ubc_data.tar.gz (1.3GB)
```
- Next, to prepare the files for submission, please copy the following files into the `sub_input/` directory as shown below:
```
sub_input/
└── ubc_data/
    ├── input/
    │   ├── add_to_cart.parquet (66MB)
    │   ├── relevant_clients.npy (7.6MB)
    │   ├── product_buy.parquet (22MB)
    │   ├── remove_from_cart.parquet (24MB)
    │   ├── product_properties.parquet (54MB)
    │   ├── page_visit.parquet (1.1GB)
    │   └── search_query.parquet (296MB)
    ├── target/
    │   ├── active_clients.npy (5.7MB)
    │   ├── popularity_propensity_sku.npy (928B)
    │   ├── propensity_sku.npy (928B)
    │   ├── popularity_propensity_category.npy (928B)
    │   └── propensity_category.npy (928B)
    └── product_properties.parquet (54MB)
```

## Setup and Execution

Run the following commands step-by-step:

### Setup
```bash
$ docker compose up -d
```

### Create embeddings for local validation and stacking
```bash
$ docker exec -it feature_engineering_container python -m feature_engineering.aggregated_features_baseline.create_embeddings \
    --data-dir ./input/ubc_data/ \
    --embeddings-dir ./result/feature_engineering/ \
    --top-n 10 \
    --num-price-bins 5 \
    --random-state 42
```

```bash
cd result/feature_engineering/
zip -r embeddings.zip embeddings.npy client_ids.npy
```
- After execution, files should be created in `result/feature_engineering`.
- These files will be used for validation and stacking model creation in downstream tasks.

### Create embeddings for submission
```bash
$ docker exec -it feature_engineering_container python -m feature_engineering.aggregated_features_baseline.create_embeddings \
    --data-dir ./sub_input/ubc_data/ \
    --embeddings-dir ./result/submission_feature_engineering/ \
    --top-n 10 \
    --num-price-bins 5 \
    --random-state 42
```
```bash
cd result/submission_feature_engineering/
zip -r embeddings.zip embeddings.npy client_ids.npy
```
- After execution, files should be created in `result/submission_feature_engineering`.
- These files will be used for submission and stacking model inference.

## Hardware
- Operating System: Windows 11
- Memory (RAM): 128 GB
- Graphics: Nvidia RTX3090
- CPU: AMD Ryzen Threadripper 3970X