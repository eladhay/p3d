# Offline slice evidence

Use the exact project and record its hash before slicing. Keep the project,
isolated application data and slice output separate. Inspect `p3d slice --help`
for plate selection and required directories.

1. Check native information, process exit, result data, warnings and the exact
   package produced. An old file in a reused directory cannot prove a new result.
2. Use `p3d gcode-report` to examine integrity, effective settings and active tools.
   Compare against the intended process. Identify the source of every discrepancy.
3. Use `p3d layer-render` on the actual G-code to examine bed contact, islands,
   first supported layers, material transitions and thin features. Inspect closure
   and tool changes per plate. Compare path complexity with `p3d toolpath`.
4. Use `p3d approval-bundle` to gather evidence for review. Check the final hash
   and regenerate evidence after any change. Keep generated reports private until
   reviewed. They can include file names, settings or diagnostic paths.

A saved project profile, external observation and physical outcome describe
different things. The offline engine cannot observe loaded spools, device state,
camera images or exact hardware routing. Never equate an approval bundle with
print permission, successful submission or a physical result.
