# Security

## Report a problem privately

Use [Report a vulnerability](https://github.com/eladhay/p3d/security/advisories/new)
under the repository's Security tab. If that form is unavailable, withhold all
details. Ask only for a private reporting channel in a public issue. Never post a
vulnerability, reproduction, credential, model or log in a public discussion.

Include the affected p3d version, platform, impact, expected behavior and minimal
steps using generated geometry and fake identifiers. Keep real device data,
system paths, account details, project files and diagnostic archives private.

## Local use

- Start with offline commands. Keep inputs and generated files in a dedicated
  workspace. Restrict access to that workspace and inspect outputs before sharing.
- Use trusted tools from verified sources. A checksum supplied alongside an
  untrusted download cannot establish its origin. Native tool installation runs
  code from the selected asset.
- Leave native sandboxing enabled. An isolated run still sees parts of the host
  filesystem read-only and can change workspace contents. Keep sensitive files
  and environment variables out of the execution environment. Never expose a
  printer, Docker socket or credentials to untrusted code.
- Optional agent calls can disclose prompts and tool results to a model provider.
  Use only authorized synthetic data when testing. Tests use fakes.
- Offline analysis grants no permission to communicate with a device or start
  a print. Keep the approval gates intact. A report or a successful slice cannot
  establish physical safety, fit or print success.

## Maintainer setup

Before accepting reports, enable GitHub private vulnerability reporting and
verify the form from an account without write access. Review fork approvals,
require review and successful checks on the default branch, keep Actions
permissions read-only, and enable supported secret scanning, push protection
and dependency alerts. Use disposable hosted runners without secrets, private
network routes or deployment access. Review changes to workflows, release
checks, package inputs and approved digests together.
