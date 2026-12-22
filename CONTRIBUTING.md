# Contributing to p3d

Use original synthetic fixtures such as boxes, cylinders and meshes generated
by the tests. Describe their origin and the failure they reproduce. Keep models,
screenshots, captures, receipt or inventory records, machine paths, diagnostic
archives, session links and credentials out of Git, issues and logs. Keep any
local inventory outside the checkout. See [SECURITY.md](SECURITY.md) for
private reporting.

## Linux checks

Use a clean Git checkout as a regular user on a disposable Linux machine with
Python 3.11 or 3.12, Git, bubblewrap, Xvfb and xauth. Use a fresh virtual
environment and an empty output directory. The locks include the build tools
and core dependencies for Linux x86-64 and arm64. Installing from PyPI and
pulling image layers require network access. The tests use synthetic inputs
and fake clients. No model provider key or printer is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -I tools/release_check.py
version=$(python -c 'import sys; print("%d%d" % sys.version_info[:2])')
python -m pip --isolated install --no-cache-dir --only-binary=:all: --require-hashes -r "constraints/ci-$version.txt"
python -m build --no-isolation
python -I tools/release_check.py dist/*.whl dist/*.tar.gz
python -m pip install --no-index --no-deps dist/*.whl
python -m pip check
python -m tools.check_isolation
python -m unittest discover -s tests -t . -v
p3d tool-report
```

Stage intended changes before checking Git. The checker compares the index with
the working files, rejects links, and checks the approved inventory and image
digests. It does not scan untracked files or prior history. Use
`python -I tools/release_check.py --tree DIR` for an export containing only
source files. Inspect package contents manually too. The checker reads wheel
and sdist members in memory and rejects nested archives, unknown files,
unexpected ownership metadata and selected private markers. Review changes to
the allowlist alongside the source materials.

The isolation check requires a real bubblewrap run. It fails if the regression
is skipped or if the test process can reach a host listener, see the home
directory marker or write outside the workspace. Use a machine configured for
unprivileged namespaces. Keep system-wide security settings intact. The hosted
workflow can add a per-executable AppArmor rule for the system bubblewrap
binary on its disposable Ubuntu VM.

## Local container checks

With exactly one reviewed wheel in `dist/`, build the core analysis image.
The context permits the wheel, a hash lock and the release checker. The final
image runs as an unprivileged user and excludes the optional agent SDK.

```bash
docker build -t p3d-offline .
docker run --rm --network none --cap-drop ALL p3d-offline tool-report
```

The separate, optional Studio smoke test targets Linux amd64. It downloads
the official [Ubuntu AppImage](https://github.com/bambulab/BambuStudio/releases/tag/v02.08.02.61)
and verifies the pinned digest before extraction. This check exercises CLI
startup only. The manual workflow accepts no URL or digest inputs.

```bash
docker build --platform linux/amd64 -t p3d/bambu-studio:02.08.02.61 docker/bambu-studio
docker run --rm --network none --cap-drop ALL p3d/bambu-studio:02.08.02.61 --help
```

Look for the Studio usage line and a successful exit. Neither workflow pushes
images or publishes packages. Jobs run only on public repositories. Tests run
for pull requests and pushes to main. The manual image check requires the
default branch.

## Updating pins

- Resolve dependencies for each supported Python and architecture in a clean
  environment. Use `python -m pip --isolated install --dry-run --ignore-installed --no-cache-dir --only-binary=:all: --report report.json numpy scipy matplotlib pillow build setuptools wheel`
  outside the checkout. Verify each wheel, release version and SHA-256 against
  PyPI. Combine both architectures' digests for each exact version. Check the
  locks with fresh installs and run the full suite. Keep resolver reports local.
- Match action commit IDs to releases in the original upstream repository.
  Review action inputs, runtime and changes before updating. Check both
  workflow files with actionlint.
- Verify multi-platform base image digests with Docker Official Images.
  For Studio, verify the exact asset name and GitHub release digest directly
  in the upstream release record. Verify the SquashFS offset with `unsquashfs -s -o`
  on the pinned file. Update the image and tests together and
  repeat the offline smoke test. The Ubuntu package set can change with its
  signed archive updates.
