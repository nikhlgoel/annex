# Reading list for the next research phase

Dated 2026-12-04. What the project still needs from papers, in the order of what each would change. Every DOI and arXiv
id below was checked on 2026-12-04 against Crossref or arXiv (title, authors, year, venue); the Europe PMC links in tier B
are the ones opened for `human-memory.md`. A status of **abstract only** means the note's claims rest on the abstract.

How to hand a paper over: put the PDF in `docs/research/papers/` (git-ignored: most are under publishers' copyright and the
repository is public) or give it to the assistant directly. For each one the assistant reads the full text, checks the claims
the note makes against it, marks them verified, partly verified or wrong in `human-memory.md`, and revises
`docs/framework/MEMORY.md` where the paper changes a rule. A claim whose source cannot be read stays marked unverified and is
not a design input (`docs/HANDOVER.md`, section 6, item 9).

## A. Needed to finish T042 (full text not yet read)

| # | Paper | Link | Why Annex needs it | Access |
|---|---|---|---|---|
| A1 | Foster & Wilson 2006. Reverse replay of behavioural sequences in hippocampal place cells during the awake state. *Nature* | https://doi.org/10.1038/nature04587 | Replay as the model for the consolidation job (R27): what is replayed, in which order | paywalled |
| A2 | Diekelmann & Born 2010. The memory function of sleep. *Nat Rev Neurosci* | https://doi.org/10.1038/nrn2762 | Systems consolidation during sleep: the review the note leans on for "consolidate offline, in small interleaved steps" (R27); seen only as a search snippet so far | paywalled |
| A3 | Hupbach, Gomez & Hardt 2007. Reconsolidation of episodic memories: a subtle reminder triggers integration of new information. *Learn Mem* | https://doi.org/10.1101/lm.365707 (PDF: https://learnmem.cshlp.org/content/14/1-2/47.full.pdf) | The human reconsolidation result behind "do not mutate on read; supersede" (R23). The note calls it contested; the original was never opened | free, but blocks scripts: open in a browser |
| A4 | Tulving & Thomson 1973. Encoding specificity and retrieval processes in episodic memory. *Psychol Rev* | https://doi.org/10.1037/h0020071 | Context-dependent retrieval, the basis of neighbour and session expansion (R26), which was measured and not adopted as a default | paywalled |
| A5 | Reyna & Brainerd 1995. Fuzzy-trace theory: an interim synthesis. *Learn Individ Differ* | https://doi.org/10.1016/1041-6080(95)90031-4 | Gist against verbatim traces: what a `summarised` record may claim to preserve (R22, R27) | read 2026-12-23 (reprint from Cornell) |
| A6 | Roediger & McDermott 1995. Creating false memories: remembering words not presented in lists. *J Exp Psychol Learn Mem Cogn* | https://doi.org/10.1037/0278-7393.21.4.803 (PDF: http://psychnet.wustl.edu/memory/wp-content/uploads/2018/04/Roediger-McDermott-1995_JEPLMC.pdf) | The original false-memory experiment behind the misinformation-injection suite (R22) | free PDF, host refused a script |
| A7 | Johnson, Hashtroudi & Lindsay 1993. Source monitoring. *Psychol Bull* | https://doi.org/10.1037/0033-2909.114.1.3 | The core of source classes (`observed`, `told`, `inferred`, `summarised`; R22). **Abstract only** so far; the most important one on this list | paywalled |
| A8 | Loftus 2005. Planting misinformation in the human mind: a 30-year investigation of the malleability of memory. *Learn Mem* | https://doi.org/10.1101/lm.94705 | Misinformation effects; supports the "never upgrade a class by promotion" rule (R22). **Abstract only** | likely free; blocks scripts |
| A9 | Kanerva 1988. *Sparse Distributed Memory*. MIT Press, chapters 1 to 3 | (book; no DOI checked) | Content-addressable memory; background only, no rule depends on it | library |

## B. Abstract only so far, and a rule rests on them

All of these were opened through Europe PMC for the abstract. Where the paper is open access the full text can be fetched with
`docs/research/fetch_papers.py` (extend its list) or the link below.

| Paper | Link | Rule it bears on |
|---|---|---|
| Kumaran, Hassabis & McClelland 2016. What learning systems do intelligent agents need? CLS theory updated. *Trends Cogn Sci* | https://europepmc.org/article/MED/27315762 | R27: complementary learning systems, interleaving |
| Cepeda et al. 2006. Distributed practice in verbal recall tasks. *Psychol Bull* | https://europepmc.org/article/MED/16719566 | R25: activation as a ranking prior (spacing) |
| Roediger & Karpicke 2006. Test-enhanced learning. *Psychol Sci* | https://europepmc.org/article/MED/16507066 | R25: retrieval strengthens what is retrieved |
| Anderson & Schooler 1991. Reflections of the environment in memory. *Psychol Sci* | https://dyurovsky.github.io/learning-humans-machines/class/13-class/papers/anderson1991.pdf | R25: power-law recency and frequency (open PDF) |
| Murre & Dros 2015. Replication and analysis of Ebbinghaus' forgetting curve. *PLoS One* | https://pmc.ncbi.nlm.nih.gov/articles/PMC4492928/ | R25: the form of the forgetting curve (open access; one subject) |
| Howard & Kahana 2002. A distributed representation of temporal context. *J Math Psychol* | https://people.bu.edu/marc777/docs/HowardKahana02-JMP.pdf | R24, R26: time-aware retrieval, contiguity (open PDF) |
| Tse et al. 2007. Schemas and memory consolidation. *Science* | https://europepmc.org/article/MED/17412951 | R27: consolidation is fast when a schema exists |
| Nader, Schafe & LeDoux 2000. Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval. *Nature* | https://europepmc.org/article/MED/10963596 | R23: the original rodent reconsolidation result |
| Chalkia et al. 2020. No persistent attenuation of fear memories in humans: a registered replication. *Cortex* | https://pmc.ncbi.nlm.nih.gov/articles/PMC7115861/ | R23: why mutate-on-read was rejected (open access, blocks scripts) |
| Murre 2021. The Godden and Baddeley (1975) experiment on context-dependent memory: a replication. *R Soc Open Sci* | https://pmc.ncbi.nlm.nih.gov/articles/PMC8568063 | R26: the context effect is fragile (open access) |

The full reference list, with what was read of each, is in `human-memory.md`.

## C. For the engine side of the next phase (optional; none of it blocks a memory rule)

These are the papers behind Annex's index, search and replication, for deciding what to build against rather than copy. Annex
is not meant to be a clone of any of them (see the project notes): the point of reading them is to know what they proved and
what they assumed.

| Topic | Paper | Link |
|---|---|---|
| Graph index (the algorithm Annex's HNSW implements) | Malkov & Yashunin 2018/2020. Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs. *IEEE TPAMI* | https://arxiv.org/abs/1603.09320 and https://doi.org/10.1109/TPAMI.2018.2889473 |
| Filtered search (Annex's `acorn` mode) | Patel, Kraft, Guestrin et al. 2024. ACORN: performant and predicate-agnostic search over vector embeddings and structured data. *SIGMOD* | https://arxiv.org/abs/2403.04871 and https://doi.org/10.1145/3654923 |
| Quantisation (Annex's PQ; the RaBitQ prototype idea) | Jégou, Douze & Schmid 2011. Product quantization for nearest neighbor search. *IEEE TPAMI* | https://doi.org/10.1109/TPAMI.2010.57 |
| | Gao & Long 2024. RaBitQ: quantizing high-dimensional vectors with a theoretical error bound for approximate nearest neighbor search. *SIGMOD* | https://arxiv.org/abs/2405.12497 and https://doi.org/10.1145/3654970 |
| The comparison libraries | Douze et al. 2024. The Faiss library | https://arxiv.org/abs/2401.08281 |
| | hnswlib (code, Malkov's reference implementation) | https://github.com/nmslib/hnswlib |
| Benchmarking | Aumüller, Bernhardsson & Faithfull 2018. ANN-Benchmarks: a benchmarking tool for approximate nearest neighbor algorithms | https://arxiv.org/abs/1807.05614 (results: https://ann-benchmarks.com/) |
| Updates to a live index | Singh et al. 2021. FreshDiskANN: a fast and accurate graph-based ANN index for streaming similarity search | https://arxiv.org/abs/2105.09613 |
| Hybrid search | Cormack, Clarke & Buettcher 2009. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR* | https://doi.org/10.1145/1571941.1572114 |
| | Robertson & Zaragoza 2009. The probabilistic relevance framework: BM25 and beyond. *Found Trends Inf Retr* | https://doi.org/10.1561/1500000019 |
| | Thakur et al. 2021. BEIR: a heterogeneous benchmark for zero-shot evaluation of information retrieval models | https://arxiv.org/abs/2104.08663 |
| Replication (Annex's Raft) | Ongaro & Ousterhout 2014. In search of an understandable consensus algorithm. *USENIX ATC* | https://raft.github.io/raft.pdf |

## D. Agent-memory prior art already read in full (for reference)

LongMemEval https://arxiv.org/abs/2410.10813, LoCoMo https://arxiv.org/abs/2402.17753, Zep https://arxiv.org/abs/2501.13956, Mem0
https://arxiv.org/abs/2504.19413, HippoRAG https://arxiv.org/abs/2405.14831, Generative Agents https://arxiv.org/abs/2304.03442,
MemGPT https://arxiv.org/abs/2310.08560 (abstract only), A-MEM https://arxiv.org/abs/2502.12110 (abstract only), and the two
critiques of LoCoMo-based vendor numbers (the Zep blog and the Penfield Labs audit, `human-memory.md` [45] and [46]).
