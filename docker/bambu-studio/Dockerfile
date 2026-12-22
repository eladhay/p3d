# Official Linux x86-64 release asset and GitHub release digest, reviewed as a pair.
# https://github.com/bambulab/BambuStudio/releases/tag/v02.08.02.61
FROM ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
RUN test "$(dpkg --print-architecture)" = amd64 \
 && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl xvfb xauth libgl1 libegl1 libglu1-mesa libgtk-3-0t64 libwebkit2gtk-4.1-0 \
      libgstreamer1.0-0 libgstreamer-plugins-base1.0-0 libsecret-1-0 libfuse2t64 locales \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 -o /tmp/bs.AppImage \
      'https://github.com/bambulab/BambuStudio/releases/download/v02.08.02.61/BambuStudio_ubuntu24.04-v02.08.02.61-20260820225108.AppImage' \
 && echo 'd501b103fac5424513ec0e8d6bc145fb30719de2c7d94d7320d723740c81a7fd  /tmp/bs.AppImage' | sha256sum --strict -c - \
 && chmod +x /tmp/bs.AppImage
# The pinned type-2 AppImage contains a SquashFS filesystem at this byte offset.
# Extract it without executing the embedded launcher. Recheck the offset with every release.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends squashfs-tools \
 && rm -rf /var/lib/apt/lists/*
RUN --network=none unsquashfs -s -o 944632 /tmp/bs.AppImage \
 && unsquashfs -no-progress -processors 1 -no-xattrs -strict-errors -o 944632 -d /opt/bambu-studio /tmp/bs.AppImage \
 && test -x /opt/bambu-studio/AppRun && rm /tmp/bs.AppImage
ENV LANG=C.UTF-8 HOME=/tmp
USER 65532:65532
# Wait for a display number from Xvfb directly. Bound startup even on emulated CPUs.
ENTRYPOINT ["bash", "-ec", "coproc SCREEN { exec Xvfb -displayfd 1 -nolisten tcp -screen 0 1280x1024x24; }; read -r -t 20 n <&\"${SCREEN[0]}\" || { echo \"Xvfb did not start\" >&2; exit 69; }; export DISPLAY=\":$n\"; exec /opt/bambu-studio/AppRun \"$@\"", "p3d-studio"]
