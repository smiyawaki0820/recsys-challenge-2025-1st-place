#!/bin/bash

set -eux

cd input
wget https://data.recsys.synerise.com/dataset/ubc_data/ubc_data.tar.gz
mkdir -p ubc_data
tar -xzvf ubc_data.tar.gz -C ubc_data