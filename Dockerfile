# Grand Challenge "invoke" algorithm container: OWL R3 "CONCH composition" (frozen CONCH v1.5 tiles -> 32-prototype PANTHER composition -> ridge-Cox).
# NO weights inside the image: upload model.tar.gz (see README_BUILD.md) as the algorithm's Model; GC extracts it to /opt/ml/model.
# PRIVATE ONLY: the weights are CONCH v1.5 (CC-BY-NC-ND 4.0, gated). Keep the GC algorithm private.
FROM --platform=linux/amd64 pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime AS owl_composition

ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/hf_home HF_MODULES_CACHE=/tmp/hf_modules \
    MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=4

RUN groupadd -r user && useradd -m --no-log-init -r -g user user
USER user
WORKDIR /opt/app

RUN python -m venv --system-site-packages --without-pip /home/user/venv
ENV PATH="/home/user/venv/bin:$PATH"

COPY --chown=user:user requirements.txt requirements-nodeps.txt /opt/app/
RUN python -m pip install --no-cache-dir --no-color -r /opt/app/requirements.txt \
 && python -m pip install --no-cache-dir --no-color --no-deps -r /opt/app/requirements-nodeps.txt

COPY --chown=user:user app.py inference.py /opt/app/
COPY --chown=user:user src /opt/app/src
COPY --chown=user:user config /opt/app/config

LABEL org.grand-challenge.api-method="invoke"
ENTRYPOINT ["python", "app.py"]
