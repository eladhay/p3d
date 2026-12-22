# Optional analysis and CAD environments

The engine's core installation includes NumPy, SciPy, Matplotlib and Pillow.
For the supported checks, follow [the Linux build instructions](../CONTRIBUTING.md)
and choose [Python 3.11](../constraints/ci-311.txt) or
[Python 3.12](../constraints/ci-312.txt). Neither the CI jobs nor the Docker image
reads the three historical files below.

For optional tools, use a separate environment. The extras declared in
[pyproject.toml](../pyproject.toml) are version ranges. Resolve and review them
for the target host, including transitive dependencies, before installing.
Record exact versions and the origin of any native binaries. Installing an
extra does not verify that the host supports every operation.

| Extra | Purpose | Historical versions for comparison |
| --- | --- | --- |
| `corroborate` | Cross-check mesh analysis with trimesh and PyMeshLab | trimesh 4.12.2 and PyMeshLab 2025.7.post1 |
| `cad` | Use CadQuery to build solids and exchange STEP models | CadQuery 2.6.1 and cadquery-ocp 7.8.1.1.post1 |
| Core scientific libraries | Compare older numerical and rendering results on Python 3.12 | NumPy 2.5.2, SciPy 1.18.1 and Matplotlib 3.11.1 |

From a source checkout, inspect the proposed resolution in a disposable environment.
These commands access a package index and request wheels only.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --dry-run --only-binary=:all: '.[corroborate,cad]'
```

If both optional groups are needed, install a reviewed resolution and run
`python -m pip check`. For a reproducible deployment, record hashes for the
entire resolution and use [pip hash checking](https://pip.pypa.io/en/stable/topics/secure-installs/).
Choose the interpreter through `automation_python` in the
[configuration](../config.example.toml). Check availability with `p3d tool-report`
and test a simple generated part before trusting a more complex result.

## Reconstructing earlier environments

- [Version constraints](../constraints/qualified.txt) records the seven comparison
  pins. A constraints file limits versions during resolution. It does not install
  a complete environment.
- [Analysis requirements](../constraints/analysis-requirements.hashed.txt) retains
  the seven Python 3.12 analysis tools and artifact hashes. Its input was the
  seven exact version lines. The analysis environment included lxml, manifold3d,
  NetworkX, NumPy, SciPy, Shapely and trimesh.
- [Automation archive](../constraints/automation-requirements.hashed.txt) records
  40 historical package versions with their original hashes. All entries are
  comments. Five versions had published advisories at review time. Keep this
  list for comparing older installations, and resolve a maintained environment
  independently. Do not strip the comments to install it.

The two lists share a NumPy version. Their original hashes identify the
artifacts that belonged to each environment. A hash match does not establish
software safety or compatibility. Compare current release metadata and advisories
through the [PyPI release API](https://docs.pypi.org/api/json/#get-a-release).
For a changed toolchain, compare geometry, topology, units, exported assemblies
and rendered views on the same generated inputs. Document any discrepancy and
keep optional-tool results distinct from native slicing and print evidence.
