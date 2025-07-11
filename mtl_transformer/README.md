# Multi-Task Learning with Transformer
This repository contains the 1st place solution for the RecSys Challenge 2025 (rintaro's part).  
It uses a Transformer-based multi-task learning model.

## Environment Requirements
- **OS**: Debian GNU/Linux 11 (bullseye)
- **CPU**: Intel(R) Xeon(R) CPU @ 2.30GHz
- **Memory**: 76 GB
- **GPU**: 1x NVIDIA Tesla V100
- **CUDA Version**: 12.4
- **Docker**: Docker version 27.5.1

## Data Preparation
```bash
./download_competition_data.sh
```

## Setup
```bash
docker build . -t recsys
docker container run -it --gpus all --shm-size 72g -v $PWD:/workspace recsys bash
```

## Training
1. Create dataset for training
```bash
python src/create_dataset.py --dataset_type local --split_data
```

2. Run train script

Model weights will be saved in the `results/weights/` directory.
```bash
python src/train.py --dataset_type local
```

## Create Embeddings
### For Local Validation / Stacking
1. Create dataset for embeddings (used for local validation and stacking model training)
```bash
python src/create_dataset.py --dataset_type local
```

2. Create embeddings
```bash
python src/create_embeddings.py --dataset_type local --model_path results/weights/your_model_name.ckpt
```
3. Zip embeddings
```bash
cd results/local_embeddings
zip -r rintaro.zip embeddings.npy client_ids.npy
```

### For Submission
1. Create dataset for embeddings (used for stacking model input)
```bash
python src/create_dataset.py --dataset_type sub 
```

2. Create embeddings
```bash
python src/create_embeddings.py --dataset_type sub --model_path results/weights/your_model_name.ckpt
```

3. Zip embeddings
```bash
cd results/sub_embeddings
zip -r rintaro.zip embeddings.npy client_ids.npy
```
