//! Writing a graph out as flat arrays and reading it back (a child module of `graph`, so that it can use the graph's
//! private pieces without widening them).
//!
//! The arrays are those of `annex.index.saved.SavedGraph`, and [`Graph::load`] is a port of `HNSWIndex.load`: the same
//! arrays give the same graph on both sides. They may come from a damaged file, so [`Saved::check`] looks at all of them
//! before anything is built, and a graph that is refused changes nothing.

use super::{
    reselect_core, resolve_threads, run_parallel, Given, Graph, GraphError, Visits, NONE, NO_NODE,
    ROOT,
};

/// A node on a higher level is not saved: each level is a table as long as the graph.
const MAX_LEVEL: i32 = 63;

/// The links of a graph. Rows are numbered as they were when it was written out.
pub struct Saved<'a> {
    /// The row whose node carries each row: itself for a node, `NONE` for a row that is not in the graph.
    pub carrier: &'a [u32],
    /// The top level of each node, -1 for a row that is not one.
    pub level: &'a [i32],
    /// The parent of each node in the layer-0 tree, `ROOT` for one, `NONE` for a row that is not a node.
    pub parent: &'a [u32],
    /// The length of each list: level 0 first, nodes ascending within a level.
    pub degree: &'a [u32],
    /// The lists themselves, one after another.
    pub links: &'a [u32],
    pub entry: u32,
}

/// [`Saved`], owned.
pub struct Dump {
    pub carrier: Vec<u32>,
    pub level: Vec<i32>,
    pub parent: Vec<u32>,
    pub degree: Vec<u32>,
    pub links: Vec<u32>,
    pub entry: u32,
}

/// `lists[level][row]`, empty where the row has no node on the level.
type Lists<'a> = Vec<Vec<&'a [u32]>>;

fn refuse<T>(what: &str) -> Result<T, GraphError> {
    Err(GraphError::Shape(format!("saved graph: {what}")))
}

fn need(ok: bool, what: &str) -> Result<(), GraphError> {
    if ok {
        Ok(())
    } else {
        refuse(what)
    }
}

impl<'a> Saved<'a> {
    /// Refuse anything the writes of a [`Graph`] could not have left (a port of `SavedGraph.check`): every link inside its
    /// level, every list within its cap, and one tree over layer 0 whose links are in both lists. A walk over such a graph
    /// ends, reads no row that is not there and can reach every row.
    fn check(&self, m: usize, m_max0: usize) -> Result<Lists<'a>, GraphError> {
        let rows = self.level.len();
        need(0 < rows && rows < ROOT as usize, "no rows, or too many")?;
        need(self.carrier.len() == rows && self.parent.len() == rows, "columns of unequal length")?;
        let top = self.level.iter().copied().max().unwrap_or(-1);
        need((0..=MAX_LEVEL).contains(&top), "no nodes, or a level out of range")?;
        let is_node = |r: u32| self.level.get(r as usize).is_some_and(|&l| l >= 0);
        for (r, (&carrier, &level)) in self.carrier.iter().zip(self.level).enumerate() {
            need(level >= -1, "a level out of range")?;
            need((carrier as usize == r) == (level >= 0), "a node that does not carry itself")?;
            need(carrier == NONE || is_node(carrier), "a row carried by a row that is no node")?;
        }
        need(self.level.get(self.entry as usize) == Some(&top), "a wrong entry point")?;
        let lists = self.lists(rows, top, m, m_max0)?;
        self.check_tree(&lists[0], m)?;
        Ok(lists)
    }

    fn lists(
        &self,
        rows: usize,
        top: i32,
        m: usize,
        m_max0: usize,
    ) -> Result<Lists<'a>, GraphError> {
        let mut lists: Lists<'a> = Vec::new();
        let (mut degrees, mut rest) = (self.degree.iter(), self.links);
        for lv in 0..=top {
            let cap = if lv == 0 { m_max0 + m + 1 } else { m };
            let mut layer: Vec<&[u32]> = vec![&[]; rows];
            let mut seen = vec![NONE; rows];
            for (r, slot) in layer.iter_mut().enumerate().filter(|(r, _)| self.level[*r] >= lv) {
                let Some(&degree) = degrees.next() else { return refuse("a list is missing") };
                need(degree as usize <= cap, "a list over its cap")?;
                let Some((list, after)) = rest.split_at_checked(degree as usize) else {
                    return refuse("a wrong number of links");
                };
                rest = after;
                for &n in list {
                    let level = self.level.get(n as usize).copied().unwrap_or(-1);
                    need(level >= lv, "a link that leaves its level")?;
                    need(n as usize != r, "a node linked to itself")?;
                    let last = std::mem::replace(&mut seen[n as usize], r as u32);
                    need(last != r as u32, "a link twice")?;
                }
                *slot = list;
            }
            lists.push(layer);
        }
        need(degrees.next().is_none(), "a wrong number of lists")?;
        need(rest.is_empty(), "a wrong number of links")?;
        Ok(lists)
    }

    fn check_tree(&self, bottom: &[&[u32]], m: usize) -> Result<(), GraphError> {
        let mut kids = vec![0usize; self.level.len()];
        let mut roots = 0;
        for (r, (&up, &level)) in self.parent.iter().zip(self.level).enumerate() {
            need((up == NONE) == (level < 0), "a node outside the tree")?;
            if up == ROOT {
                roots += 1;
            } else if up != NONE {
                let Some(above) = bottom.get(up as usize) else {
                    return refuse("a parent that is no row");
                };
                let both = above.contains(&(r as u32)) && bottom[r].contains(&up);
                need(both, "a tree link not in both lists")?;
                kids[up as usize] += 1;
                need(kids[up as usize] <= m, "a node with too many children")?;
            }
        }
        need(roots == 1, "not one root")?;
        // every node leads to the root: walk up, and stop where an earlier walk has been
        let mut done = vec![false; self.level.len()];
        for start in 0..self.level.len() as u32 {
            let (mut at, mut steps) = (start, 0);
            while at < ROOT && !done[at as usize] {
                at = self.parent[at as usize];
                steps += 1;
                need(steps <= self.level.len(), "a circle in the tree")?;
            }
            let end = at;
            at = start;
            while at != end {
                done[at as usize] = true;
                at = self.parent[at as usize];
            }
        }
        Ok(())
    }

    /// The key each node has once the rows of `gone` have left and the others are numbered again from 0, in order; and
    /// how many stay. As in `hand_over`, a node whose own row leaves goes to the lowest row that it still carries.
    fn names(&self, gone: &[bool]) -> Result<(Vec<u32>, usize), GraphError> {
        let mut names = vec![NONE; gone.len()];
        let mut key = 0;
        for (r, &carrier) in self.carrier.iter().enumerate().filter(|(r, _)| !gone[*r]) {
            need(carrier != NONE, "a row that stays is not in it")?;
            if carrier as usize == r || names[carrier as usize] == NONE {
                names[carrier as usize] = key;
            }
            key += 1;
        }
        Ok((names, key as usize))
    }
}

impl Graph {
    /// The graph as flat arrays for rows `0..rows`; `None` for one that has no saved form (empty, or too many levels).
    pub fn dump(&self, rows: usize) -> Option<Dump> {
        let entry = self.entry?;
        if rows < self.high || self.max_level > MAX_LEVEL {
            return None;
        }
        let mut out = Dump {
            carrier: (0..rows as u32).map(|r| self.node_of(r).unwrap_or(NONE)).collect(),
            level: self.levels[..self.high].to_vec(),
            parent: self.parent[..self.high].to_vec(),
            degree: Vec::new(),
            links: Vec::new(),
            entry,
        };
        out.level.resize(rows, -1);
        out.parent.resize(rows, NO_NODE);
        for (lv, layer) in self.links.iter().enumerate().take(self.max_level as usize + 1) {
            for (list, _) in layer.iter().zip(&self.levels).filter(|(_, &l)| l >= lv as i32) {
                out.degree.push(list.len() as u32);
                out.links.extend_from_slice(list);
            }
        }
        Some(out)
    }

    /// Fill this empty graph with a saved one, without the rows of `gone` (a port of `HNSWIndex.load`). The rows that stay
    /// take the keys 0, 1, 2, ... in order, and `data` holds theirs. The nodes that leave do so all at once: a list that
    /// named one is chosen again from what is left of it and of the lists of those that left, and the parts the tree falls
    /// into are joined. The graph is the same for every number of `threads`. On an error nothing has changed.
    pub fn load(
        &mut self,
        data: &[f32],
        saved: &Saved<'_>,
        gone: &[bool],
        threads: usize,
    ) -> Result<(), GraphError> {
        need(self.high == 0, "only an empty graph can be loaded")?;
        let before = saved.check(self.m, self.m_max0)?;
        need(gone.len() == saved.level.len(), "a mask of another length")?;
        let (names, stay) = saved.names(gone)?;
        need(stay > 0, "no row stays")?;
        self.check(data, Some(stay as u32 - 1))?;

        let mut g = Graph::new(self.dim, self.metric, self.m, self.m_max0, self.ef_construction);
        g.arrive(stay as u32 - 1);
        let name = |r: u32| names[r as usize];
        let mut nodes: Vec<(u32, usize)> = names
            .iter()
            .enumerate()
            .filter(|(_, &key)| key != NONE)
            .map(|(r, &k)| (k, r))
            .collect();
        nodes.sort_unstable();
        for &(key, r) in &nodes {
            g.make_node(key, saved.level[r] as usize);
            g.max_level = g.max_level.max(saved.level[r]);
            let up = saved.parent[r];
            // cut where the parent has left: the parts are joined below
            g.parent[key as usize] = if up == ROOT || name(up) == NONE { ROOT } else { name(up) };
        }

        let mut hurt: Vec<(usize, u32, Vec<u32>)> = Vec::new();
        for (lv, lists) in before.iter().enumerate().take(g.links.len()) {
            for &(key, r) in nodes.iter().filter(|&&(_, r)| saved.level[r] >= lv as i32) {
                let kept: Vec<u32> =
                    lists[r].iter().map(|&n| name(n)).filter(|&n| n != NONE).collect();
                if kept.len() < lists[r].len() {
                    let left = lists[r].iter().filter(|&&n| name(n) == NONE);
                    let via = left.flat_map(|&n| lists[n as usize]).map(|&n| name(n));
                    let mut pool: Vec<u32> = kept.iter().copied().chain(via).collect();
                    pool.retain(|&n| n != NONE && n != key);
                    pool.sort_unstable();
                    pool.dedup();
                    hurt.push((lv, key, pool));
                }
                g.links[lv][key as usize] = kept;
            }
        }
        let mut scratch: Vec<Visits> =
            (0..resolve_threads(threads)).map(|_| Visits::new()).collect();
        let (rows, cap, parent) = (g.rows(data), [self.m_max0, self.m], &g.parent[..]);
        let (lists, calls) = run_parallel(hurt.len(), &mut scratch, |i, _, calls| {
            let (lv, key, pool) = &hurt[i];
            let tree = (*lv == 0).then_some(parent);
            reselect_core(rows, calls, tree, *key, pool, cap[(*lv).min(1)])
        });
        *g.distance_calls.get_mut() += calls;
        for ((lv, key, _), list) in hurt.iter().zip(lists) {
            g.links[*lv][*key as usize] = list;
        }

        for &(key, _) in &nodes {
            need(g.claim(g.rows(data), key) == key, "two nodes hold the same vector")?;
        }
        let staying = saved.carrier.iter().zip(gone).filter(|(_, &gone)| !gone);
        for (key, (&carrier, _)) in staying.enumerate() {
            let (key, node) = (key as u32, name(carrier));
            if key != node {
                let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
                let equal = g.row(data, key).iter().zip(g.row(data, node)).all(same);
                need(equal, "a copy whose vector is not its node's")?;
                g.shared.join(node, key);
            }
        }
        match name(saved.entry) {
            NONE => g.reelect_entry(),
            entry => g.entry = Some(entry),
        }
        g.join_parts();

        #[cfg(feature = "s5")]
        {
            g.codes = self.codes.take();
        }
        g.walk_codes = self.walk_codes;
        *self = g;
        for key in 0..stay as u32 {
            self.refresh_code(data, key);
        }
        Ok(())
    }

    /// Join the parts of a layer-0 tree that was cut to the part of the entry point (a port of the end of `_mend_tree`).
    fn join_parts(&mut self) {
        let Some(entry) = self.entry else { return };
        let nodes: Vec<u32> =
            (0..self.levels.len() as u32).filter(|&k| self.levels[k as usize] >= 0).collect();
        // node -> the root of its part
        let mut part = vec![NONE; self.levels.len()];
        for &key in &nodes {
            let (mut path, mut at) = (Vec::new(), key);
            while part[at as usize] == NONE && self.parent[at as usize] != ROOT {
                path.push(at);
                at = self.parent[at as usize];
            }
            let root = if part[at as usize] == NONE { at } else { part[at as usize] };
            part[at as usize] = root;
            for n in path {
                part[n as usize] = root;
            }
        }
        let mut whole = vec![false; self.levels.len()];
        whole[part[entry as usize] as usize] = true;
        for root in nodes {
            if self.parent[root as usize] != ROOT || whole[root as usize] {
                continue;
            }
            let mut near = self.links[0][root as usize].clone();
            near.retain(|&n| whole[part[n as usize] as usize]);
            if near.is_empty() {
                near.push(entry);
            }
            let parent = self.tree().room(&near, &Given::new(), root);
            for (a, b) in [(parent, root), (root, parent)] {
                if !self.links[0][a as usize].contains(&b) {
                    self.links[0][a as usize].push(b);
                }
            }
            self.parent[root as usize] = parent;
            whole[root as usize] = true;
        }
    }
}
