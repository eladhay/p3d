# Optional model access

The inventory, geometry, assembly and verification commands run without an AI client.
Choose these commands for confidential work. Installing the agent extra only adds
the client dependency. Invoking `p3d agent` starts an external model conversation.

The provider receives the task text, selected model name, tool descriptions and schemas,
system instructions and the two public workflow guides. Later requests include the
conversation so far, tool calls and their results. A reference request can send the
full text of a listed guide. Reports can include names, measurements, hashes,
source metadata, settings, diagnostic text and excerpts from project files. Paths can
appear in these results. The agent shortens some large reports, replaces the task's
absolute directory prefix in ordinary JSON paths and omits exception details. These
measures cannot remove arbitrary private content.

Use a new, dedicated workspace containing only data you may share. Keep credentials,
stock files, personal notes and confidential projects outside it. A tool may write
new files or run configured modeling and slicing software. Check your runtime and
isolation settings before use. Avoid giving the agent a broad working directory.

Only the documents listed by `p3d rules --list-docs` are available to
`read_reference`. An edited guide or rule file fails the agent’s content check.
The agent has no inventory file selector and checks bills of
materials against empty stock. Run `p3d inventory` separately for local stock.
No agent tool can read printer state, switch lights, operate a camera or send a print.
