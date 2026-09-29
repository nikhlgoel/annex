## What this changes

<!-- One or two sentences. What behaviour is different after this PR? -->

Closes #

## Why

<!-- The problem this solves. Link the issue or the benchmark that motivated it. -->

## How

<!-- The approach, and anything a reviewer would otherwise have to reverse-engineer
     from the diff. Call out anything you considered and rejected. -->

## Evidence

<!-- Correctness claims in this repo are executable. Show the evidence. -->

- [ ] `make test` passes locally
- [ ] `make lint` and `make type` are clean
- [ ] New behaviour has tests; bug fixes have a test that fails without the fix
- [ ] For performance changes: `make bench` before/after numbers are in this PR
- [ ] For on-disk format changes: recovery from the previous format is tested
- [ ] Docs updated (`docs/`, docstrings, README) where behaviour changed

```
paste the relevant test / benchmark output here
```

## Risk

<!-- What could this break? Which layer does it touch? Is it reversible? -->

- Layer(s):
- Backwards compatible on disk:
- Rollback plan:
