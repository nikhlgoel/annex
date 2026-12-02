# TLA+ specifications

`EdgeSync.tla` restates the edge-sync model of `benchmarks/experiments/sync_impl_model.py` in TLA+, so an
independent tool (TLC) can check it over every reachable state for the given bounds, not just up to a depth.

Expected results (from the Python checker):

| Config | Expected |
|---|---|
| `EdgeSync_no_tomb.cfg` | `Refinement` and `NoErasedPayload` violated (erased data returns) |
| `EdgeSync_never.cfg` | no violation |
| `EdgeSync_stable.cfg` | violated: a state sent before the erase arrives after the tombstone is collected |
| `EdgeSync_stable_reject.cfg` | no violation |

Run (TLA+ tools v1.8.0 from the official GitHub release, inside a container without network):

```
curl -L -o tla2tools.jar https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar
docker run --rm --network none -v "$PWD":/spec -w /spec eclipse-temurin:21-jre \
  java -cp tla2tools.jar tlc2.TLC -workers 4 -config EdgeSync_stable.cfg EdgeSync.tla
```

Status: **run by TLC (2026-12-02); all four configurations give the expected result**
([`tlc-results.txt`](tlc-results.txt)). The run used Java directly, with no container: check the jar
against the digest of the release asset first (`sha256sum tla2tools.jar`; GitHub shows it on the
release page and in the API's `digest` field), then run it without a network, for example
`unshare -rn java -cp tla2tools.jar tlc2.TLC -workers 4 -config EdgeSync_stable.cfg EdgeSync.tla`.

TLC stops at the first invariant a state breaks, so the configs, which list all three invariants,
show only `Refinement` for the two that fail. To see each invariant, check it alone (replace the
`INVARIANTS` line); `tlc-results.txt` is that matrix. `holds` means exhaustive for the bounds in the
`.cfg` files (two replicas, three events, two messages in flight), not for all sizes.
