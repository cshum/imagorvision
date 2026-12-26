ARG GOLANG_VERSION=1.27.5
ARG BASE_IMAGE=ghcr.io/cshum/imagor-base:vips8.18.8-r23
ARG DEV_BASE_IMAGE=${BASE_IMAGE}-dev

FROM golang:${GOLANG_VERSION}-bookworm AS golang-base

FROM ${BASE_IMAGE} AS native-base

FROM ${DEV_BASE_IMAGE} AS builder

ARG TARGETARCH
ARG ORT_VERSION=1.32.0
ARG ENABLE_MAGICK=false
ARG ENABLE_MOZJPEG=false

COPY --from=golang-base /usr/local/go /usr/local/go

RUN set -eux; \
  ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
  case "${ARCH}" in \
    amd64) \
      ORT_ARCH="x64"; \
      ORT_SHA256="bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503"; \
      ;; \
    arm64) \
      ORT_ARCH="aarch64"; \
      ORT_SHA256="81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939"; \
      ;; \
    *) \
      echo "Unsupported architecture: ${ARCH}" >&2; \
      exit 1; \
      ;; \
  esac; \
  ORT_DIR="onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}"; \
  curl -fsSL "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_DIR}.tgz" -o /tmp/ort.tgz; \
  echo "${ORT_SHA256}  /tmp/ort.tgz" | sha256sum -c -; \
  mkdir -p /tmp/ort /opt/imagor/include/onnxruntime /opt/imagor/lib/pkgconfig; \
  tar -xzf /tmp/ort.tgz -C /tmp/ort; \
  cp -a "/tmp/ort/${ORT_DIR}/include/." /opt/imagor/include/onnxruntime/; \
  cp -a "/tmp/ort/${ORT_DIR}/lib"/libonnxruntime.so* /opt/imagor/lib/; \
  printf '%s\n' \
    'prefix=/opt/imagor' \
    'libdir=${prefix}/lib' \
    'includedir=${prefix}/include/onnxruntime' \
    '' \
    'Name: libonnxruntime' \
    'Description: ONNX Runtime C API' \
    "Version: ${ORT_VERSION}" \
    'Libs: -L${libdir} -lonnxruntime' \
    'Cflags: -I${includedir}' \
    > /opt/imagor/lib/pkgconfig/libonnxruntime.pc; \
  rm -rf /tmp/ort /tmp/ort.tgz

ENV GOPATH=/go
ENV PATH=/usr/local/go/bin:/go/bin:$PATH
ENV CGO_ENABLED=1
ENV PKG_CONFIG_PATH=/opt/imagor/lib/pkgconfig
ENV CGO_CFLAGS="-O3 -I/opt/imagor/include"
ENV CGO_LDFLAGS="-L/opt/imagor/lib -Wl,-rpath,/opt/imagor/lib"

WORKDIR ${GOPATH}/src/github.com/cshum/imagorvision

COPY go.mod go.sum ./

RUN go mod download

COPY . .

RUN go build -ldflags "-s -w" -o ${GOPATH}/bin/imagorvision ./cmd/imagorvision/main.go

FROM native-base AS runtime
LABEL maintainer="adrian@cshum.com"

ARG ENABLE_MAGICK=false
ARG ENABLE_MOZJPEG=false

RUN DEBIAN_FRONTEND=noninteractive \
  apt-get update && \
  apt-get upgrade -y && \
  apt-get install --no-install-recommends -y \
  curl \
  media-types && \
  if [ "$ENABLE_MAGICK" = "true" ]; then \
    apt-get install --no-install-recommends -y imagemagick; \
  fi && \
  ln -s /usr/lib/$(uname -m)-linux-gnu/libjemalloc.so.2 /usr/local/lib/libjemalloc.so && \
  mkdir -p /var/cache/fontconfig && \
  chmod 777 /var/cache/fontconfig && \
  rm -rf /var/lib/apt/lists/* && \
  rm -rf /etc/fonts/conf.d/10-sub-pixel-rgb.conf /etc/fonts/conf.d/11-lcdfilter-default.conf

COPY --from=builder /opt/imagor/lib/libonnxruntime.so* /opt/imagor/lib/
COPY --from=builder /go/bin/imagorvision /opt/imagor/bin/imagorvision
RUN ln -s /opt/imagor/bin/imagorvision /usr/local/bin/imagorvision

ENV VIPS_WARNING=0
ENV MALLOC_ARENA_MAX=2
ENV LD_PRELOAD=/usr/local/lib/libjemalloc.so
ENV LD_LIBRARY_PATH=/opt/imagor/lib
ENV FONTCONFIG_PATH=/etc/fonts
ENV XDG_CACHE_HOME=/tmp
ENV VIPS_VECTOR=167772160

ENV PORT=8000

# use unprivileged user
USER nobody

ENTRYPOINT ["/usr/local/bin/imagorvision"]

EXPOSE ${PORT}
