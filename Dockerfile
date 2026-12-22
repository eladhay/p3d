# Build one wheel from a clean checkout first. See CONTRIBUTING.md.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14 AS base

FROM base AS builder
COPY tools/release_check.py /check.py
COPY constraints/ci-312.txt /lock.txt
COPY dist/p3d-*.whl /wheels/
RUN set -eu; set -- /wheels/*.whl; test "$#" = 1; python -I /check.py "$1"
RUN python -m pip --isolated download --no-cache-dir --disable-pip-version-check \
      --only-binary=:all: --require-hashes -r /lock.txt -d /wheels
RUN --network=none python -m pip --isolated install --no-cache-dir --no-index \
      --only-binary=:all: --find-links=/wheels --prefix=/runtime p3d

FROM base AS engine
COPY --from=builder /runtime/ /usr/local/
WORKDIR /work
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
USER 65532:65532
RUN --network=none python -m pip check
ENTRYPOINT ["p3d"]
