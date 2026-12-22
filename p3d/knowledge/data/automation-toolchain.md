# Local tools

Run `p3d tool-report` to inventory available runtimes. Keep tests, caches, models
and output in a dedicated task directory. Verify the active isolation mechanism
before processing untrusted inputs. A working executable alone cannot establish
that isolation is active.

Use OpenSCAD for parametric constructive geometry. Keep imported assets under the
workspace root. Review warnings, export a new mesh, and measure the result.
For native slicing, check the target printer and settings and use a separate data
directory. Tool installation and container image acquisition may require a network
connection. Record versions and digests separately from project evidence.

Optional tools provide independent checks or alternate modeling methods.

- CadQuery supports B-rep design and STEP exchange. Keep the source script and
  compare exported meshes to the intended interfaces.
- PyMeshLab can corroborate topology. Investigate differences in reported boundary
  edges, non-manifold geometry, signed volume or disconnected bodies before repair.
- PrusaSlicer can compare mesh slicing behavior. Keep its settings, files and
  output separate from any authoritative Bambu Studio project. It cannot confirm
  compatibility with a different printer profile.

Only run trusted scripts. Keep optional dependencies in isolated environments.
Record missing tools as gaps and distinguish geometric analysis from an actual slice.
