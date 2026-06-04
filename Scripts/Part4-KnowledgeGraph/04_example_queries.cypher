// ============================================================================
// Example Queries: Route Planning & Knowledge Graph Exploration
// ============================================================================
//
// These are example Cypher queries you can run once your graph is loaded.
// Copy-paste into Neo4j Browser or cypher-shell.
//
// Replace $target_hash / $start_hash with actual WL hashes from your data.
// ============================================================================


// ============================================================================
// A. BASIC LOOKUPS
// ============================================================================

// A1. Find all reactions involving a specific molecule (as reactant OR product)
MATCH (m:Molecule {wl_hash: $mol_hash})-[rel]-(rxn:Reaction)
RETURN type(rel) AS role, rxn.reaction_id AS reaction, rxn.response AS bond_changes;

// A2. Find all papers reporting a specific reaction
MATCH (rxn:Reaction {reaction_id: $rxn_id})-[:HAS_REPORT]->(rpt:Report)-[:REPORTED_IN]->(p:Paper)
RETURN p.doi, rpt.direction, rpt.status, rpt.ssm_barrier, rpt.irc_barrier;

// A3. Find all reactions reported in a specific paper
MATCH (p:Paper {doi: "10.1021/ja400325w"})<-[:REPORTED_IN]-(:Report)<-[:HAS_REPORT]-(rxn:Reaction)
MATCH (reactant)-[:IS_REACTANT]->(rxn)-[:YIELDS]->(product)
RETURN reactant.wl_hash AS reactant,
       product.wl_hash AS product,
       rxn.response AS bond_changes;


// ============================================================================
// B. ONE-STEP RETROSYNTHESIS
// ============================================================================

// B1. "What can I make this target molecule FROM?"
//     Find all immediate precursors of a target
MATCH (target:Molecule {wl_hash: $target_hash})
      <-[:YIELDS]-(rxn:Reaction)
      <-[:IS_REACTANT]-(precursor:Molecule)
RETURN precursor.wl_hash AS precursor,
       rxn.response AS bond_changes,
       rxn.reaction_id AS reaction;

// B2. "What can I MAKE from this starting material?"
//     Find all products reachable in one step
MATCH (start:Molecule {wl_hash: $start_hash})
      -[:IS_REACTANT]->(rxn:Reaction)
      -[:YIELDS]->(product:Molecule)
RETURN product.wl_hash AS product,
       rxn.response AS bond_changes;


// ============================================================================
// C. MULTI-STEP ROUTE FINDING
// ============================================================================

// C1. Find all 2-step synthesis routes to a target
//     target <-- rxn2 <-- intermediate <-- rxn1 <-- starting_material
MATCH (target:Molecule {wl_hash: $target_hash})
      <-[:YIELDS]-(rxn2:Reaction)
      <-[:IS_REACTANT]-(intermediate:Molecule)
      <-[:YIELDS]-(rxn1:Reaction)
      <-[:IS_REACTANT]-(start:Molecule)
RETURN start.wl_hash AS starting_material,
       rxn1.response AS step1_changes,
       intermediate.wl_hash AS intermediate,
       rxn2.response AS step2_changes,
       target.wl_hash AS target;

// C2. Variable-length path: find ANY route up to N steps
//     This uses Neo4j's variable-length relationship pattern.
//     Caution: keep max depth small (3-5) on large graphs to avoid blowup.
MATCH path = (target:Molecule {wl_hash: $target_hash})
             (()<-[:YIELDS]-(:Reaction)<-[:IS_REACTANT]-())*
             (start:Molecule)
WHERE length(path) <= 6  // max 3 reaction steps (each step = 2 hops)
RETURN [n IN nodes(path) WHERE n:Molecule | n.wl_hash] AS molecules,
       [n IN nodes(path) WHERE n:Reaction | n.response] AS bond_changes,
       length(path) / 2 AS num_steps
ORDER BY num_steps ASC
LIMIT 20;

// C3. Shortest path between two molecules (any direction)
MATCH path = shortestPath(
  (a:Molecule {wl_hash: $start_hash})-[*..10]-(b:Molecule {wl_hash: $target_hash})
)
RETURN path;


// ============================================================================
// D. GRAPH ANALYTICS
// ============================================================================

// D1. Most "connected" molecules (hubs in the reaction network)
//     These are molecules involved in the most reactions.
MATCH (m:Molecule)-[rel]-(rxn:Reaction)
RETURN m.wl_hash AS molecule,
       count(DISTINCT rxn) AS num_reactions
ORDER BY num_reactions DESC
LIMIT 20;

// D2. Papers with the most unique reactions
MATCH (p:Paper)<-[:REPORTED_IN]-(:Report)<-[:HAS_REPORT]-(rxn:Reaction)
RETURN p.doi, count(DISTINCT rxn) AS unique_reactions
ORDER BY unique_reactions DESC
LIMIT 20;

// D3. Reaction network degree distribution
//     (How many molecules are involved in exactly 1, 2, 3, ... reactions?)
MATCH (m:Molecule)-[]-(rxn:Reaction)
WITH m, count(DISTINCT rxn) AS degree
RETURN degree, count(m) AS num_molecules
ORDER BY degree;

// D4. Find "dead-end" products (molecules that are products but never reactants)
//     These are terminal nodes in synthesis — potential final targets.
MATCH (m:Molecule)<-[:YIELDS]-(:Reaction)
WHERE NOT EXISTS { (m)-[:IS_REACTANT]->(:Reaction) }
RETURN m.wl_hash, count(*) AS times_as_product
ORDER BY times_as_product DESC
LIMIT 20;

// D5. Find "source" molecules (reactants that are never products)
//     These are potential commercially available starting materials.
MATCH (m:Molecule)-[:IS_REACTANT]->(:Reaction)
WHERE NOT EXISTS { (m)<-[:YIELDS]-(:Reaction) }
RETURN m.wl_hash, count(*) AS times_as_reactant
ORDER BY times_as_reactant DESC
LIMIT 20;


// ============================================================================
// E. BARRIER-BASED QUERIES (for enumerated reactions)
// ============================================================================

// E1. Find low-barrier reactions for a target molecule
MATCH (target:Molecule {wl_hash: $target_hash})
      <-[:YIELDS]-(rxn:Reaction)
      -[:HAS_REPORT]->(rpt:Report)
WHERE rpt.irc_barrier IS NOT NULL AND rpt.irc_barrier < 20.0
RETURN rxn.reaction_id, rpt.irc_barrier, rpt.ssm_barrier, rpt.direction
ORDER BY rpt.irc_barrier ASC;

// E2. Compare barriers across reports for the same reaction
MATCH (rxn:Reaction {reaction_id: $rxn_id})-[:HAS_REPORT]->(rpt:Report)
WHERE rpt.irc_barrier IS NOT NULL
RETURN rpt.report_id, rpt.direction, rpt.status,
       rpt.ssm_barrier, rpt.irc_barrier
ORDER BY rpt.irc_barrier ASC;

