// =============================================================================
// hub_inspection_queries.cypher
// =============================================================================
// Purpose: Extract complete chemical-environment information for the top
// hub molecules in the Pd knowledge graph. Used to disambiguate which WL-hash
// isomers correspond to which chemical species (charge state, coordination
// state, constitutional isomer) for the manuscript sub-subsection on hub
// molecules in §3.2.1.
//
// Run each query separately in the Neo4j Browser, or pipe through cypher-shell:
//   cat hub_inspection_queries.cypher | cypher-shell -u neo4j -p <password> \
//                                                    -d <database>
//
// Output format note: the `graph` property contains the BEL adjacency string
// for each molecular fragment. This is the connectivity information needed to
// disambiguate WL-hashes that share a formula but represent different chemical
// environments (free vs metal-bound, charged vs neutral, etc.).
// =============================================================================

// -----------------------------------------------------------------------------
// QUERY 1: Top corpus-wide hubs (all formulas, top 10 by degree)
// -----------------------------------------------------------------------------
MATCH (m:Molecule)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
ORDER BY degree DESC
LIMIT 10
RETURN m.wl_hash         AS hash,
       m.formula         AS formula,
       m.atom_count      AS atoms,
       m.heavy_atom_count AS heavy_atoms,
       m.graph           AS bel_graph,
       degree
ORDER BY degree DESC;


// -----------------------------------------------------------------------------
// QUERY 2: All H entries (3 distinct WL-hashes share formula "H")
// -----------------------------------------------------------------------------
MATCH (m:Molecule {formula: 'H'})
OPTIONAL MATCH (m)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
RETURN m.wl_hash AS hash,
       m.formula AS formula,
       m.graph   AS bel_graph,
       degree
ORDER BY degree DESC;


// -----------------------------------------------------------------------------
// QUERY 3: All H2O entries (2 distinct WL-hashes share formula "H2O")
// -----------------------------------------------------------------------------
MATCH (m:Molecule {formula: 'H2O'})
OPTIONAL MATCH (m)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
RETURN m.wl_hash AS hash,
       m.formula AS formula,
       m.graph   AS bel_graph,
       degree
ORDER BY degree DESC;


// -----------------------------------------------------------------------------
// QUERY 4: Top 5 Pd-bisphosphine hubs (C9H23P2Pd and C9H24OP2Pd)
// -----------------------------------------------------------------------------
MATCH (m:Molecule)
WHERE m.formula IN ['C9H23P2Pd', 'C9H24OP2Pd']
OPTIONAL MATCH (m)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
RETURN m.wl_hash AS hash,
       m.formula AS formula,
       m.graph   AS bel_graph,
       degree
ORDER BY degree DESC
LIMIT 10;


// -----------------------------------------------------------------------------
// QUERY 5: Charge-state proxy via formula triples
// -----------------------------------------------------------------------------
// For a given parent neutral formula, find species that differ by exactly one
// hydrogen (proxy for q = +1 / 0 / -1 protonation states for many molecules).
// Run for any specific formula of interest, e.g., C2H3O2 vs C2H4O2 (acetate
// vs acetic acid).
MATCH (m1:Molecule {formula: 'C2H4O2'})
OPTIONAL MATCH (m1)-[r1:IS_REACTANT|YIELDS]-()
WITH m1, count(r1) AS deg_neutral
MATCH (m2:Molecule {formula: 'C2H3O2'})
OPTIONAL MATCH (m2)-[r2:IS_REACTANT|YIELDS]-()
WITH m1, deg_neutral, m2, count(r2) AS deg_anion
RETURN m1.wl_hash AS neutral_hash, m1.graph AS neutral_graph, deg_neutral,
       m2.wl_hash AS anion_hash,   m2.graph AS anion_graph,   deg_anion
ORDER BY deg_neutral DESC, deg_anion DESC
LIMIT 5;


// -----------------------------------------------------------------------------
// QUERY 6: Pd-only mega-hubs (highest-degree Pd-containing species)
// -----------------------------------------------------------------------------
MATCH (m:Molecule)
WHERE m.formula CONTAINS 'Pd'
OPTIONAL MATCH (m)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
ORDER BY degree DESC
LIMIT 10
RETURN m.wl_hash         AS hash,
       m.formula         AS formula,
       m.atom_count      AS atoms,
       m.heavy_atom_count AS heavy_atoms,
       m.graph           AS bel_graph,
       degree;


// -----------------------------------------------------------------------------
// QUERY 7: Hub-by-formula summary (aggregated across isomeric WL-hashes)
// -----------------------------------------------------------------------------
MATCH (m:Molecule)
OPTIONAL MATCH (m)-[r:IS_REACTANT|YIELDS]-()
WITH m, count(r) AS degree
RETURN m.formula AS formula,
       count(m) AS n_isomers,
       sum(degree) AS total_degree,
       max(degree) AS max_isomer_degree,
       min(degree) AS min_isomer_degree
ORDER BY total_degree DESC
LIMIT 25;
