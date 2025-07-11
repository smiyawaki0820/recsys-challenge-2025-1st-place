FROM nvcr.io/nvidia/pytorch:25.05-py3

COPY requirements.txt .
RUN pip install -r requirements.txt

WORKDIR /workspace
COPY src /workspace/src