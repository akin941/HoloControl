# Architecture Decision Records

An ADR records one significant, hard-to-reverse decision: the context that
forced it, the options actually considered, the choice, and the trade-off
being accepted. It is written once the evidence exists, not before.

Rules:

- ADRs are numbered sequentially (`0001-`, `0002-`, ...) and are never
  renumbered.
- Once a decision's status is `accepted`, the file is never edited to
  change the reasoning. If circumstances change, write a new ADR and update
  the old one's `Status` line to `superseded by ADR NNNN`.
- `Status: proposed` means the evidence has been gathered and a
  recommendation made, but the project owner has not yet confirmed it. Only
  the project owner moves a proposal to `accepted` -- an ADR proposing an
  architectural pivot is not itself authorization to start building it.
- Cite real measurements, not estimates. Where something was not measured,
  the ADR says so plainly rather than presenting a guess as data.
