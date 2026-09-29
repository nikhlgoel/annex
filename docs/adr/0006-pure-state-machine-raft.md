# ADR 0006: Implement Raft as a pure, tick-driven state machine

- **Status**: Accepted
- **Date**: 2026-09-08
- **Deciders**: @nikhlgoel

## Context

Consensus code is where distributed systems break, and the failure modes —
split brain, a committed entry lost after a leader change, a follower that
diverges — appear only under partitions, message loss and reordering. A test
suite that spawns processes and sleeps cannot reproduce them reliably, so the
bugs surface in production instead.

## Decision

`RaftNode` has no threads, no sockets and no clock. Its entire interface is:

```python
node.tick(now_ms)            -> list[Message]
node.handle(message, now_ms) -> list[Message]
```

Time is a parameter. `ClusterSimulator` supplies a virtual network with
configurable latency, drop rate and partitions. `RaftService` (which does own a
lock and can own a thread) and the transports sit strictly outside the protocol.

## Alternatives considered

| Option | Why not |
|---|---|
| Threads and real sockets in the node | Untestable failure modes; flaky CI; sleeps in tests |
| `asyncio` inside the node | Better, but the event loop is still a scheduler the test cannot control deterministically |
| Use an existing Raft library | Reasonable for a product, but see [ADR-0001](0001-implement-from-scratch.md) |

## Consequences

- "A minority partition cannot advance `commit_index`" and "logs reconverge
  byte-for-byte after healing" are ordinary unit tests that run in
  milliseconds and never flake.
- The HTTP transport was added later **without changing a line of protocol
  code** — which is the strongest evidence the separation is real.
- **Accepted cost:** the caller must drive `tick()`. `RaftService.start()`
  provides a thread for people who just want it to run, but the node cannot
  "just work" on its own, and that is deliberate.
- Logical time means the node cannot detect a stalled peer by wall clock; it
  only knows what the driver tells it.
