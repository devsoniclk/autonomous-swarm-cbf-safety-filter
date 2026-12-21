# Security Policy

## Reporting a vulnerability

Please do not open a public issue with the details of a security problem: an
issue is visible to everyone, including whoever would use it.

Private vulnerability reporting is **not enabled** on this repository yet, so
there is no private report form to link here. Until it is enabled:

1. Open an issue that says only that you have a security report to make, and how
   to reach you. Leave out the details and the reproducer.
2. A maintainer will open a private channel and reply there.

## What the Security Audit workflow does and does not cover

The `Security Audit` workflow runs `swarm-cbf audit --path autonomous_swarm_cbf`.
That command checks three things, all of them about the tree rather than about
how the code behaves:

- **Leaked secrets**: strings matching the patterns in
  `SecurityAuditor.SECRET_PATTERNS`.
- **Licence contamination**: copyleft text, and whether the licence reads as
  permissive.
- **Provenance**: the author/org markers and the trailer the audit requires.

A green run means none of those three was found. It does **not** mean the code
is free of exploitable defects. Nothing in the workflow exercises the safety
filter, the QP solver or the server against adversarial input, and the solver
path in particular has not been audited for inputs that make it slow or
infeasible.

## What to include in a report

- the commit or version you tested
- what you did, step by step, and what happened
- what you expected to happen instead, and what a correct system would have done
- anything that shows the impact, for example a trajectory that should have been
  filtered and was not, or a request that makes the solver hang

Reports are acknowledged within 72 hours. Please give a fix a reasonable chance
before writing about the problem publicly.
