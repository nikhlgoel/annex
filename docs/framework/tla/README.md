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

Status: written, **not yet run by TLC**. The automated session that wrote it was not permitted to
execute the downloaded jar; the Python checkers remain the checked artefacts until it is run.
