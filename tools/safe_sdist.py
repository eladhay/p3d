"""Build portable sdists without usernames, group names or workstation metadata."""

import gzip
import os
from pathlib import Path
import tarfile

from setuptools.command.sdist import sdist


class SafeSdist(sdist):
    def make_archive(self, base_name, format, root_dir=None, base_dir=None, owner=None, group=None):
        if format != "gztar" or not base_dir or Path(base_dir).name != base_dir:
            raise ValueError("expected a single package directory and a .tar.gz sdist")
        epoch = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
        target = Path(f"{base_name}.tar.gz")
        target.parent.mkdir(parents=True, exist_ok=True)

        def public_metadata(info):
            if not (info.isfile() or info.isdir()):
                raise ValueError("only regular files and directories are permitted in the sdist")
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mode = 0o755 if info.isdir() or info.mode & 0o111 else 0o644
            info.mtime = epoch
            info.pax_headers.clear()
            return info

        with target.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=epoch) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as archive:
                archive.add(Path(root_dir or ".") / base_dir, arcname=base_dir, filter=public_metadata)
        return str(target)
