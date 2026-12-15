# Review disposition

| Finding | Resolution / status |
|---|---|
| B1, T1–T4, D4–D5 | README and guide corrected; no causal attribution beyond evidence |
| B2, A4 | PARITY.md proposes explicit gates; reviewer approval pending |
| B3 | PARITY.md records legacy failure behavior and diagnostic status; improved mode deferred |
| B4, D1, T9 | Detached worktree recipe, full pins, readable failures, unused variable removed; Fedora reproduction not rerun |
| T5, D6 | Promotion applied; analysis and plot regenerated |
| T6 | Repeatability check deferred to Patch 1 gate |
| T7–T8 | FP32 evidence and BMAG limitation documented |
| T10 | Algorithm differences labeled; helper not run |
| A1–A3 | Planned independent mode, restored DE order, Xopt revision rationale and matrix pin |
| D2–D3 | Unsupported smoke claim removed; executed status corrected |
| D7–D8 | Central findings table, separate measurement instructions and decisions |

Focused verification: check this commit changes only patch0 documentation/tools, evidence unchanged; inspect README, guide and PARITY.md against REVIEW.md; confirm thresholds and failure policy before coding; inspect worktree recipe and rerun saved-array analysis if desired (no notebooks). Record approval or specific remaining blocker. No new benchmark campaign.
