# Human memory mechanisms as engineering features for an agent vector memory

Method note. PubMed was blocked (cookie wall), so journal abstracts were read via the Europe PMC record (europepmc.org/article/MED/<PMID>). Claims below rest on what the abstract or text actually says; I did not read full texts of most journal papers. arXiv papers were read in full text (PDF). Items I could not open are marked UNVERIFIED. Reference numbers [n] are in the list at the end.

## 1. Complementary learning systems (CLS) and replay
(a) Finding. Memories are first stored by fast synaptic change in the hippocampal system; these changes "support reinstatement of recent memories in the neocortex", neocortical synapses "change a little on each reinstatement", and remote memory rests on accumulated neocortical change [1]. Interleaved, gradual learning lets the cortex find structure; fast learning in the cortex alone would disrupt it [1]. The 2016 update adds that replay allows "goal-dependent weighting of experience statistics" and that neocortical learning "can be rapid for information that is consistent with known structure" [2]. Rodent work shows reverse replay rate scales with reward [23]; a normative theory predicts replay order by expected utility (preprint version read) [24].
(b) Evidence: strong for the two-speed architecture and for replay as a phenomenon; moderate for the exact functional claims (what replay is for is still debated; [24] is a model, not a test).
(c) Sources: [1], [2], [23], [24]. Sleep-consolidation review (Diekelmann & Born 2010) only seen as a search snippet: UNVERIFIED.
(d) Engineering reading. Two tiers: an append-only episodic store (verbatim records, fast write, full provenance) and a slower derived tier (consolidated summaries/entities/links) built by an offline job that replays batches of episodes, prioritised by utility (recent, surprising, frequently retrieved, goal-relevant) and interleaved with old records, not only the newest. Metric: retrieval quality on questions that need cross-episode synthesis (LongMemEval multi-session, [43]) with and without the consolidation job, plus write latency unchanged. Risk: the derived tier is lossy and can drift from the source; every derived record must carry links to the episode IDs it came from so exact search and erasure still work (erasing an episode must invalidate dependent summaries). The analogy is loose: brains do not keep a verbatim immutable log.

## 2. Pattern separation and completion
(a) Finding. The CA3/dentate gyrus transforms similar inputs into dissimilar, nonoverlapping representations (separation); human 1.5 mm fMRI showed a strong separation bias "in, and limited to, the CA3/dentate gyrus", with completion-like bias in CA1, subiculum and entorhinal/parahippocampal cortex [4]. A review reports convergent evidence from recordings, lesions, immediate-early genes, transgenic mice and fMRI, while flagging cross-species linking challenges [3]. Completion: Hopfield's network "correctly yields an entire memory from any subpart of sufficient size" [30].
(b) Evidence: strong for separation in rodents, moderate in humans (low-resolution fMRI, indirect behavioural task).
(c) Sources: [3], [4], [30].
(d) Engineering reading. Separation: at write time, detect a near-duplicate (similarity above a threshold to an existing record) and store the new record with its discriminating differences preserved (diff fields, timestamps, scope) instead of merging or overwriting. Completion: partial-cue retrieval that returns the whole episode (parent/child expansion). Metrics: accuracy on near-duplicate pairs (similar facts that differ in one attribute, e.g. an old and a new address) at top-1; recall of full record from a fragment. Risk: dedup/merging destroys evidence; embeddings of near-identical texts collapse, so separation must use metadata/structure, not only vectors.

## 3. Forgetting
(a) Finding. Murre & Dros replicated Ebbinghaus: savings 47% at 20 min, 32% at 1 day, 4% at 31 days for their single subject (Ebbinghaus 58/34/21), a power function fit with R² ~0.99, with a possible bump at 24 h; they note table inconsistencies and a low 31-day value [5]. Anderson & Schooler found the probability that an item is needed (New York Times headlines, parental speech, email) depends on frequency, recency and pattern of past use in the same way memory availability does, and argue memory is adapted to this; they fit a power function (exponent 0.126 on Ebbinghaus data) and call a theory-based reason for power over exponential a "significant result" if found [7]. Richards & Frankland argue transience "enhances flexibility, by reducing the influence of outdated information" and "prevents overfitting", so the goal of memory is decision optimisation [6]. Retrieval-induced forgetting: a meta-analysis "largely supported inhibition accounts but also provided some challenging evidence" [11].
(b) Evidence: strong that forgetting is roughly power-law in time (n=1 replication though; [5] is one subject); moderate for the "adaptive" interpretation (a theory/argument, not a measured benefit for a database); inhibition as the mechanism of RIF is contested [11].
(c) Sources: [5], [6], [7], [11].
(d) Engineering reading. Do not delete. Instead compute a per-record base-level activation from access history, e.g. B = ln(sum of t_i^-d), and use it only as a ranking prior (soft deprioritisation) combined with similarity. Generative Agents already does a crude version (0.995 exponential recency, score = recency + importance + relevance, all weights 1, min-max scaled) [37]. Metric: MRR/recall@k on a benchmark with stale-vs-current facts (LongMemEval knowledge-update), plus tail latency when low-activation records are excluded from the first-stage index. Risk: legal retention and audit duties mean "forgetting" must be a ranking/tiering policy that never removes records; true erasure is a separate, explicit operation. Power-law decay constants from word-list savings do not transfer to agent logs; fit them to your own access data.

## 4. Spacing and testing effects
(a) Finding. Cepeda et al.: 839 assessments of distributed practice in 317 experiments; "the ISI producing maximal retention increased as retention interval increased" [8]. Roediger & Karpicke: after 5 min restudy beat testing, but on delayed tests (2 days, 1 week) prior testing gave "substantially greater retention" [9]. Rowland's meta-analysis: recall tests give larger benefits than recognition tests, supporting effortful retrieval; semantic-elaboration accounts get "limited support" [10].
(b) Evidence: strong (both replicated and meta-analysed, mostly verbal materials and educational settings).
(c) Sources: [8], [9], [10].
(d) Engineering reading. These are about human learners, so the direct analogue (an agent strengthening a record by retrieving it) is only a design analogy, not evidence. Feature: log every retrieval that was actually used in an answer (not mere top-k appearance) and update the record's access history (feeds section 3). Spacing-aware: count retrievals spread over distinct sessions more than bursts within one session. Metric: ranking improvement from usage-based priors on held-out future queries; check against a popularity-bias baseline. Risk: rich-get-richer feedback loops that bury correct but rarely used records, and privacy leakage through access logs; log retrievals, never mutate content.

## 5. Reconsolidation
(a) Finding. In rats, reactivated fear memories became labile; anisomycin in the amygdala after reactivation caused amnesia whether reactivation came 1 or 14 days after conditioning, no amnesia without reactivation, none when delayed 6 h [12]. Human extensions are shaky: a highly powered registered replication of Schiller et al.'s reactivation-extinction effect found "no persistent attenuation of fear memories in humans" [13] (the abstract states the original findings drew controversy and failed conceptual replications); a replication attempt of the Hupbach episodic "reminder" intrusion effect was "not straightforward" and its key assumption (destabilisation at re-exposure) was "not supported", explained instead by context binding and interference [14]; a 2023 critique says the theory and its boundary conditions are "vaguely defined, which has made it close to impossible to refute" [15]. Positive human reports exist but are small (n=20 cortisol-suppression study) [25a].
(b) Evidence: strong in rodents, contested in humans.
(c) Sources: [12], [13], [14], [15]; Hupbach 2007 original: UNVERIFIED.
(d) Engineering reading. Do not copy the "memories rewrite when read" idea into storage semantics. The defensible reading is the weaker one: updates should be new versions linked to the old record, written at the moment a retrieved record is contradicted. Feature: contradiction-triggered versioning (bitemporal: valid-time and recorded-time; old version stays, marked superseded). Metric: knowledge-update accuracy and "what did we believe on date X" exactness. Risk: mutation of retrieved records would break immutability, proofs and provenance; keep reads side-effect free on content.

## 6. Encoding specificity, context, temporal context
(a) Finding. Environmental context effects are reliable in a meta-analysis, but shrink when non-contextual cues are used at learning or test, or when context is mentally reinstated [16]. The famous Godden & Baddeley land/underwater study had no published replication before a 2021 attempt (16 divers) that found no same-context advantage [17]. Kahana found recall transitions are likelier and faster to adjacent input positions, with a forward asymmetry [19]; Howard & Kahana's temporal context model explains "recency and contiguity effects across time scales" using retrieved-context drift [18].
(b) Evidence: contiguity effect strong and replicated; context-dependent memory moderate and fragile (outshining); the diving result is a single small failed replication, so contested. Tulving & Thomson 1973 itself: UNVERIFIED.
(c) Sources: [16], [17], [18], [19].
(d) Engineering reading. Store a context vector or context fields with each record (session, task, time, scope, participants) and add a temporal-neighbour retrieval mode: after a hit, expand to records adjacent in the same session (forward bias). Metric: recall on questions whose answer sits in the turns next to the matching turn; gain from context-matched filters over similarity alone. Risk: context effects vanish when cues are rich, so gains may be small with strong embeddings; scope boundaries must still hard-filter (context is a ranking signal, not an access control).

## 7. Schemas and gist
(a) Finding. In rats, systems consolidation "can occur extremely quickly if an associative schema... has previously been created"; one-trial new traces became hippocampal-independent [20]. CLS update agrees for structure-consistent information [2]. Fuzzy-trace theory (gist vs verbatim): UNVERIFIED (no primary opened).
(b) Evidence: moderate (rodent paired-associate task, a single research programme).
(c) Sources: [20], [2].
(d) Engineering reading. Schema-fit gate at write: if a new record fits an existing entity/topic structure, link it cheaply and make it available in the semantic tier immediately; if it does not fit, keep it episodic only until more evidence accrues. Metric: time-to-correct-answer after a new fact on a known topic vs a novel topic; precision of auto-linking. Risk: gist is lossy and can be wrong; exact-search guarantees must always resolve to the verbatim record. HippoRAG-style graph linking is the closest prior art [42].

## 8. Salience tagging and prediction error
(a) Finding. A weak stimulation yields late LTP if strong stimulation occurred at another input of the same neuron population; the "synaptic tag decays in less than three hours" [21]. The amygdala (basolateral complex) modulates consolidation of emotionally arousing memories, acting via adrenal stress hormones and noradrenergic/cholinergic systems [22]. Prediction error: in a human movie study, predicting an ending then seeing a changed one supported later memory for the update (event memory retrieval and comparison theory) [25].
(b) Evidence: strong in animal models for tagging and amygdala modulation; moderate and mostly correlational for the prediction-error gate in humans.
(c) Sources: [21], [22], [25], [23].
(d) Engineering reading. Importance and surprise scores at write time: surprise = distance from the nearest existing records plus contradiction flag; importance = explicit agent rating or user marker. Use them to prioritise consolidation and retention tier, and to decide new-record versus update. Metric: lift in recall of high-importance records at fixed index budget; ablation versus the 1-10 LLM importance prompt in [37]. Risk: LLM-rated importance is noisy and gameable; importance should affect ranking, never legal retention class. The two-source tag-and-capture analogy (a later strong event rescues earlier weak records within a time window) is loose but testable: boost recent low-importance records near a high-importance event.

## 9. Working memory and chunking
(a) Finding. Miller reported a span of "about seven items" and that chunking raises the information held [26]. Cowan argues a "central capacity limit averaging about four chunks" under conditions that block chunking and rehearsal [27].
(b) Evidence: moderate (four is contested versus seven; both agree on chunk-limited capacity).
(c) Sources: [26], [27].
(d) Engineering reading. The analogue is the LLM context budget, not the database. Feature: return a small number of coherent chunks (grouped by episode/topic) rather than many fragments, with a hard cap on distinct groups. Metric: answer accuracy and tokens per query at k = 3..10 groups versus k flat hits (Zep reports 1.6k tokens vs 115k full context on LongMemEval-S) [40]. Risk: the number 4 is not a design constant for models with long context; tune empirically.

## 10. Source monitoring and false memory
(a) Finding. Source monitoring is inferred from qualities of experience and is "subject to error and disruption"; errors include misattributed familiarity, cryptomnesia and incorporation of fiction into fact [28]. The misinformation effect: after misleading information, memory for the past is impaired, with warnings working "only under limited circumstances" [29]. DRM false recall: UNVERIFIED primary (only seen in a secondary abstract).
(b) Evidence: strong (decades of replication in the misinformation literature, per [29]).
(c) Sources: [28], [29].
(d) Engineering reading. This is the best direct argument for what the product already has. Humans lose track of source; an agent memory should never do so. Feature: mandatory source, author, scope and timestamp on every record; separate "observed", "told by user", "inferred by model" and "summarised" classes, never merged in one embedding; retrieval returns the class and lets the agent discount inferred items. Metric: rate at which an agent states an inferred or injected claim as user-stated, in a seeded misinformation test. Risk: none in principle; cost is schema discipline. Not a mechanism to copy; a failure mode to design against.

## 11. Content-addressable and sparse models
(a) Finding. Hopfield 1982: content-addressable memory that retrieves a whole from a subpart, "weakly sensitive" to device failure [30]. Modern Hopfield networks store exponentially many patterns, retrieve in one update, and the update rule is "equivalent to the attention mechanism used in transformers" [31]. Hippocampal indexing theory: the hippocampus holds an index of neocortical areas activated by an event, and reactivating the index reactivates the cortical array [32]. Kanerva: high-dimensional random representations, tutorial [33]; Kanerva's 1988 sparse distributed memory book itself UNVERIFIED (a 2014 paper confirms SDM is a model of expert recall with a tip-of-the-tongue non-linearity [34]).
(b) Evidence: strong as mathematics and engineering; the biological claim for indexing is a theory (1986 proposal, not a proof).
(c) Sources: [30], [31], [32], [33], [34].
(d) Engineering reading. Already implemented in spirit: a vector DB is a content-addressable store, and attention-as-retrieval is exactly [31]. The useful design lesson is indexing theory: keep a small index layer (IDs, entities, graph links) pointing at full records, and use index-first retrieval with graph spreading (HippoRAG: up to 20% better on multi-hop QA, 10-30x cheaper than iterative retrieval, per its abstract) [42]. Metric: multi-hop recall. Risk: do not claim biological validity for ANN indexes.

## 12. Brain capacity and efficiency
Only primary basis found: Bartol et al. 2015 estimate at least 26 distinguishable synaptic strengths (4.7 bits per synapse) in rat hippocampal tissue, with the needed averaging "over several minutes" [35]. The Scientific American piece frames the implication as "around a quadrillion bytes" (1 PB), attributes no figure of 2.5 PB, and quotes an outside researcher (Reber) who was not an author [36]. The "2.5 petabytes" number: I found no primary source; a search summary attributed 3-5 PB to Reber's own comment, not to the study. Rejected as an engineering input.

Follow-up (round 14). The 2.5 PB figure traces to Paul Reber, "Ask the Brains", *Scientific American
Mind* 21(2):70, May 2010, doi:10.1038/scientificamericanmind0510-70, a reader Q&A column, not a
paper (https://www.scientificamerican.com/article/what-is-the-memory-capacity/, opened). Its inputs
are "about one billion neurons" with "about 1,000 connections" each; it gives no bits per connection
and no arithmetic leading to 2.5 PB, and says itself that "we do not know how to measure the size of
a memory." Its neuron count is far below the commonly cited figure of about 86 billion (Azevedo et
al. 2009, J Comp Neurol; not opened here). Verdict: an unexplained popular estimate. No design rule
in PROVE-M depends on brain capacity, so none is derived; the engine's capacity is measured in
bytes per record on real hardware. Energy figures: no primary source opened; not covered. Capacity of synapses does not equal usable episodic memory capacity.

## 13. Prior art in agent memory (full texts read)
- Generative Agents [37]: score = recency (0.995 per game hour) + importance (LLM rating 1-10) + relevance (cosine), min-max scaled, all weights 1; reflection builds higher-level memories. Evaluation was believability of behaviour in a sandbox, not retrieval accuracy.
- MemGPT [38]: OS-inspired tiered memory (not claimed human-inspired in the abstract); tested on document analysis and multi-session chat.
- Mem0 [39]: extraction and consolidation of salient facts; on LoCoMo it reports a 26% relative gain over OpenAI on an LLM-judge score and 91% lower p95 latency vs full context; per-category J: single-hop 67.13, multi-hop 51.15; on open-domain Zep scored higher (76.60 vs 75.71) in that paper.
- Zep/Graphiti [40]: temporal knowledge graph; LongMemEval-S accuracy 71.2% (gpt-4o) vs 60.2% full context, 63.8% vs 55.4% (gpt-4o-mini), latency 2.58 s vs 28.9 s; some categories worse (single-session-assistant 81.8% to 75.0% with gpt-4o-mini). Vendor-reported.
- A-MEM [41]: Zettelkasten-style linked notes with memory evolution (abstract read; no numbers verified).
- HippoRAG [42]: knowledge graph + Personalized PageRank, inspired by hippocampal indexing; multi-hop QA gains up to 20%.
- LongMemEval [43]: 500 questions, five abilities (extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention); S version about 115k tokens, M about 1.5M; GPT-4o accuracy fell from 0.870 (oracle) to 0.606 (S), a 30.3% drop; time-aware query expansion improved recall by 11.3% (rounds) and 6.8% (sessions) on average.
- LoCoMo [44]: conversations about 300 turns/9K tokens, up to 35 sessions; human F1 87.9 overall.
Criticisms. Zep's rebuttal blog [45] reports corrected Zep LoCoMo J of 75.14% and says Mem0's paper misconfigured Zep (roles, timestamps, sequential search), that a full-context baseline (~73%) beats Mem0's best (~68%), that LoCoMo is too short to stress modern contexts, has no knowledge-update test, and has answer-key problems; this is a competitor's claim. Penfield Labs' audit [46] reports 99 of 1,540 LoCoMo answers (6.4%) wrong and that a gpt-4o-mini judge accepted 62.81% of deliberately wrong but topical answers; author and conflict of interest unstated, no independent replication found. Conclusion: LoCoMo numbers across vendors are not comparable; prefer LongMemEval plus your own tests.

## Ranked shortlist (evidence-to-effort)
1. Provenance classes and source tagging on every record (observed/told/inferred/summarised) tested with a misinformation-injection suite. Evidence: sections 10 plus [28][29]; effort low; fits existing scopes/provenance.
2. Bitemporal, versioned updates instead of overwrite, with supersede links (knowledge-update tests). Evidence: reconsolidation is contested, but LongMemEval/Zep show temporal handling matters [40][43]; effort medium; keeps immutability.
3. Time-aware retrieval: date indexing and query time-range filters. Evidence: 6.8-11.3% recall gain [43]; effort low.
4. Recency/frequency/importance activation as a soft ranking prior (never deletion), ablated against similarity-only. Evidence: [7][37][5]; effort low.
5. Neighbour/session expansion (contiguity) and grouped, capped context return (chunking). Evidence: [18][19][27][40]; effort low.
6. Offline consolidation job producing linked derived summaries with back-pointers to episode IDs, replay prioritised by utility. Evidence: [1][2][42][24]; effort high but largest upside; ship last.

## Rejected or unverifiable claims
- "2.5 petabytes": no primary source found; the 1 PB estimate [35][36] is itself extrapolated from rat hippocampus.
- "Seven plus or minus two as a capacity of agent memory" and "exactly 4": contested; Miller himself called it rough [26][27].
- "Humans forget exponentially with a fixed half-life": power-law fits fit better [5][7] (one subject; use caution).
- "Memories are rewritten each time they are retrieved, so mutate on read": contested in humans [13][14][15].
- Godden & Baddeley as proof that matching context always helps: the sole replication failed [17]; meta-analysis shows fragility [16].
- Fuzzy-trace theory gist/verbatim claims, Tulving & Thomson 1973, DRM original, Hupbach 2007, Foster & Wilson replay, Diekelmann & Born, Kanerva 1988 book: UNVERIFIED (not opened).
- Vendor "state of the art" claims (Mem0 vs Zep on LoCoMo): disputed and unreproducible across parties [45][46].
- Unspecific claims that sleep "replays" every memory or that spacing/testing effects transfer to machine memory: not supported by anything opened.

## References (all abstracts via Europe PMC unless stated; URLs I opened)
[1] McClelland, McNaughton & O'Reilly 1995. Why there are complementary learning systems... Psychological Review 102(3):419. https://europepmc.org/article/MED/7624455
[2] Kumaran, Hassabis & McClelland 2016. What learning systems do intelligent agents need? CLS theory updated. Trends Cogn Sci. https://europepmc.org/article/MED/27315762
[3] Yassa & Stark 2011. Pattern separation in the hippocampus. Trends Neurosci. https://europepmc.org/article/MED/21788086
[4] Bakker, Kirwan, Miller & Stark 2008. Pattern separation in the human hippocampal CA3 and dentate gyrus. Science. https://europepmc.org/article/MED/18356518
[5] Murre & Dros 2015. Replication and analysis of Ebbinghaus' forgetting curve. PLoS One 10(7):e0120644. https://pmc.ncbi.nlm.nih.gov/articles/PMC4492928/
[6] Richards & Frankland 2017. The persistence and transience of memory. Neuron. https://europepmc.org/article/MED/28641107
[7] Anderson & Schooler 1991. Reflections of the environment in memory. Psychological Science 2(6):396. https://dyurovsky.github.io/learning-humans-machines/class/13-class/papers/anderson1991.pdf
[8] Cepeda, Pashler, Vul, Wixted & Rohrer 2006. Distributed practice in verbal recall tasks. Psychol Bull. https://europepmc.org/article/MED/16719566
[9] Roediger & Karpicke 2006. Test-enhanced learning. Psychol Sci. https://europepmc.org/article/MED/16507066
[10] Rowland 2014. The effect of testing versus restudy on retention: a meta-analytic review. Psychol Bull. https://europepmc.org/article/MED/25150680
[11] Murayama, Miyatsu, Buchli & Storm 2014. Forgetting as a consequence of retrieval: a meta-analytic review of RIF. Psychol Bull. https://europepmc.org/article/MED/25180807
[12] Nader, Schafe & LeDoux 2000. Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval. Nature. https://europepmc.org/article/MED/10963596
[13] Chalkia et al. 2020. No persistent attenuation of fear memories in humans: a registered replication of the reactivation-extinction effect. Cortex 129:496. https://europepmc.org/article/MED/32580869 (also https://www.eneuro.org/content/early/2020/12/14/ENEURO.0108-20.2020 for the citing reference)
[14] Klingmuller, Caplan & Sommer 2017. Intrusions in episodic memory: reconsolidation or interference? Learn Mem. https://europepmc.org/article/MED/28416633
[15] Schroyens, Beckers & Luyten 2023. Appraising reconsolidation theory and its empirical validation. Psychon Bull Rev. https://europepmc.org/article/MED/36085236
[16] Smith & Vela 2001. Environmental context-dependent memory: a review and meta-analysis. Psychon Bull Rev. https://europepmc.org/article/MED/11495110
[17] Murre 2021. The Godden and Baddeley (1975) experiment on context-dependent memory on land and underwater: a replication. R Soc Open Sci 8:200724. https://pmc.ncbi.nlm.nih.gov/articles/PMC8568063
[18] Howard & Kahana 2002. A distributed representation of temporal context. J Math Psychol 46:269. https://people.bu.edu/marc777/docs/HowardKahana02-JMP.pdf
[19] Kahana 1996. Associative retrieval processes in free recall. Mem Cognit. https://europepmc.org/article/MED/8822162
[20] Tse et al. 2007. Schemas and memory consolidation. Science. https://europepmc.org/article/MED/17412951
[21] Frey & Morris 1997. Synaptic tagging and long-term potentiation. Nature 385:533. https://europepmc.org/article/MED/9020359
[22] McGaugh 2004. The amygdala modulates the consolidation of memories of emotionally arousing experiences. Annu Rev Neurosci. https://europepmc.org/article/MED/15217324
[23] Ambrose, Pfeiffer & Foster 2016. Reverse replay of hippocampal place cells is uniquely modulated by changing reward. Neuron. https://europepmc.org/article/MED/27568518
[24] Mattar & Daw 2017 (bioRxiv preprint; journal version Nat Neurosci 2018 not opened). Prioritized memory access explains planning and hippocampal replay. https://doi.org/10.1101/225664
[25] Stawarczyk, Wahlheim & Zacks 2023. Adult age differences in event memory updating. Psychol Aging. https://europepmc.org/article/MED/37384437
[25a] Antypa et al. 2021. Suppressing the morning cortisol rise after memory reactivation... J Neurosci. https://europepmc.org/article/MED/34266897
[26] Miller 1956. The magical number seven, plus or minus two. Psychol Rev 63:81. https://psychclassics.yorku.ca/Miller/
[27] Cowan 2001. The magical number 4 in short-term memory. Behav Brain Sci. https://europepmc.org/article/MED/11515286
[28] Johnson, Hashtroudi & Lindsay 1993. Source monitoring. Psychol Bull. https://europepmc.org/article/MED/8346328
[29] Loftus 2005. Planting misinformation in the human mind. Learn Mem. https://europepmc.org/article/MED/16027179
[30] Hopfield 1982. Neural networks and physical systems with emergent collective computational abilities. PNAS. https://europepmc.org/article/MED/6953413
[31] Ramsauer et al. 2020. Hopfield networks is all you need. https://arxiv.org/abs/2008.02217
[32] Teyler & DiScenna 1986. The hippocampal memory indexing theory. Behav Neurosci. https://europepmc.org/article/MED/3008780
[33] Kanerva 2009. Hyperdimensional computing: an introduction. Cogn Comput 1:139. https://cs.uwaterloo.ca/~jhoey/teaching/cogsci600/papers/Kanerva09.pdf
[34] Brogliato, Chada & Linhares 2014. Sparse distributed memory: understanding the speed and robustness of expert memory. Front Hum Neurosci. https://europepmc.org/article/MED/24808842
[35] Bartol et al. 2015. Nanoconnectomic upper bound on the variability of synaptic plasticity. eLife. https://europepmc.org/article/MED/26618907
[36] Scientific American, "New estimate boosts the human brain's memory capacity 10-fold". https://www.scientificamerican.com/article/new-estimate-boosts-the-human-brain-s-memory-capacity-10-fold/
[37] Park et al. 2023. Generative agents. https://arxiv.org/abs/2304.03442 (full text read)
[38] Packer et al. 2023. MemGPT. https://arxiv.org/abs/2310.08560 (abstract read)
[39] Chhikara et al. 2025. Mem0. https://arxiv.org/abs/2504.19413 (full text read)
[40] Rasmussen et al. 2025. Zep. https://arxiv.org/abs/2501.13956 (full text read)
[41] Xu et al. 2025. A-MEM. https://arxiv.org/abs/2502.12110 (abstract read)
[42] Gutierrez et al. 2024. HippoRAG. https://arxiv.org/abs/2405.14831 (abstract and full text grep)
[43] Wu et al. 2024/ICLR 2025. LongMemEval. https://arxiv.org/abs/2410.10813 (full text read)
[44] Maharana et al. 2024. LoCoMo. https://arxiv.org/abs/2402.17753 (full text grep)
[45] Zep blog, "Lies, damn lies, & statistics: is Mem0 really SOTA in agent memory?" https://www.getzep.com/blog/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/
[46] Penfield Labs, "We audited LoCoMo". https://penfieldlabs.substack.com/p/we-audited-locomo-64-of-the-answer
Search-snippet only (not counted as verified): Letta file-system LoCoMo result (74.0%), LazyMem judge-agreement figures, Diekelmann & Born 2010.
