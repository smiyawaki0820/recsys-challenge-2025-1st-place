FROM nvcr.io/nvidia/pytorch:25.05-py3

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y zip

COPY ./docker/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt