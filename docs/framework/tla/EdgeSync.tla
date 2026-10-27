---------------------------- MODULE EdgeSync ----------------------------
(***************************************************************************)
(* Offline edge sync with erasure: a compact replica implementation        *)
(* (live entries, causal context, payload-free erase tombstones) checked   *)
(* against the causal specification, under a network that delays,         *)
(* reorders and duplicates whole-state messages.                           *)
(*                                                                         *)
(* Independent re-statement of benchmarks/experiments/sync_impl_model.py.  *)
(* TLC explores every reachable state for the given bounds (the Python     *)
(* checker stops at a depth).                                              *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets

CONSTANTS Replicas,   \* e.g. {r1, r2}
          MaxEvents,  \* bound on writes across all replicas
          NetMax,     \* bound on messages in flight
          Policy      \* "no_tomb" | "never" | "stable" | "stable_reject"

VARIABLES events, rep, net, cnt
vars == <<events, rep, net, cnt>>

Empty == [entries |-> {}, cc |-> {}, tombs |-> {}, gcwm |-> {}]

Init == /\ events = {}
        /\ rep = [r \in Replicas |-> Empty]
        /\ net = {}
        /\ cnt = [r \in Replicas |-> 0]

\* an entry or tombstone is [dot |-> <<replica, n>>, ctx |-> dots the writer had seen]
ApplyTombs(entries, tombs) == {e \in entries : \A t \in tombs : t.dot \in e.ctx}

Join(a, b) ==
  LET keep  == {e \in a.entries : e \in b.entries \/ e.dot \notin b.cc}
                 \cup {e \in b.entries : e.dot \notin a.cc}
      tombs == a.tombs \cup {t \in b.tombs : t.dot \notin a.gcwm}
  IN [entries |-> ApplyTombs(keep, tombs), cc |-> a.cc \cup b.cc,
      tombs |-> tombs, gcwm |-> a.gcwm \cup b.gcwm]

Local(r, kind) ==
  /\ Cardinality(events) < MaxEvents
  /\ LET d   == <<r, cnt[r] + 1>>
         ctx == rep[r].cc
     IN /\ events' = events \cup {[dot |-> d, kind |-> kind, ctx |-> ctx]}
        /\ rep' = [rep EXCEPT ![r] =
              [entries |-> IF kind = "upsert" THEN {[dot |-> d, ctx |-> ctx]} ELSE {},
               cc      |-> ctx \cup {d},
               tombs   |-> IF kind = "erase" /\ Policy # "no_tomb"
                             THEN rep[r].tombs \cup {[dot |-> d, ctx |-> ctx]}
                             ELSE rep[r].tombs,
               gcwm    |-> rep[r].gcwm]]
        /\ cnt' = [cnt EXCEPT ![r] = @ + 1]
        /\ UNCHANGED net

Send(r) == /\ Cardinality(net) < NetMax
           /\ net' = net \cup {[src |-> r, st |-> rep[r]]}
           /\ UNCHANGED <<events, rep, cnt>>

Deliver(r, m) ==
  /\ m.src # r
  /\ net' = net \ {m}
  /\ IF Policy = "stable_reject" /\ ~(rep[r].gcwm \subseteq m.st.cc)
       THEN UNCHANGED rep          \* a state older than a collected tombstone is refused
       ELSE rep' = [rep EXCEPT ![r] = Join(rep[r], m.st)]
  /\ UNCHANGED <<events, cnt>>

Collect(r, t) ==
  /\ Policy \in {"stable", "stable_reject"}
  /\ \A q \in Replicas : t.dot \in rep[q].cc         \* every replica has seen the erasure
  /\ rep' = [rep EXCEPT ![r] = [rep[r] EXCEPT !.tombs = @ \ {t}, !.gcwm = @ \cup {t.dot}]]
  /\ UNCHANGED <<events, net, cnt>>

Next == \E r \in Replicas :
          \/ Local(r, "upsert") \/ Local(r, "delete") \/ Local(r, "erase")
          \/ Send(r)
          \/ \E m \in net : Deliver(r, m)
          \/ \E t \in rep[r].tombs : Collect(r, t)

Spec == Init /\ [][Next]_vars

---------------------------------------------------------------------------
(* The specification: live memory as a function of the events a replica knows *)
Known(r) == {e \in events : e.dot \in rep[r].cc}

LiveSpec(E) ==
  {u \in E : /\ u.kind = "upsert"
             /\ ~\E e \in E : /\ e # u
                              /\ \/ (e.kind \in {"upsert", "delete"} /\ u.dot \in e.ctx)
                                 \/ (e.kind = "erase" /\ e.dot \notin u.ctx)}

\* REF: every replica holds exactly the live entries the specification prescribes
Refinement == \A r \in Replicas :
                {x.dot : x \in rep[r].entries} = {u.dot : u \in LiveSpec(Known(r))}

\* RET: no replica stores an upsert that an erasure it knows applies to
NoErasedPayload == \A r \in Replicas : \A x \in rep[r].entries :
                     \A e \in Known(r) : e.kind = "erase" => e.dot \in x.ctx

\* CON: replicas that have seen the same events hold the same memory
Convergence == \A r, q \in Replicas : rep[r].cc = rep[q].cc => rep[r].entries = rep[q].entries
=============================================================================
