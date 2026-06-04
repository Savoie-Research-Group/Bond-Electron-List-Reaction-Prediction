// ============================================================================
// Post-Import Setup: Constraints, Indexes, and Validation
// ============================================================================
// Run this AFTER the bulk import and AFTER starting Neo4j:
//   cypher-shell < 03_post_import.cypher
//
// Or paste sections into Neo4j Browser at http://localhost:7474
// ============================================================================


// ----------------------------------------------------------------------------
// 1. Unique constraints (also serve as indexes)
// ----------------------------------------------------------------------------

CREATE CONSTRAINT mol_wl_hash IF NOT EXISTS
  FOR (m:Molecule) REQUIRE m.wl_hash IS UNIQUE;

CREATE CONSTRAINT rxn_id IF NOT EXISTS
  FOR (r:Reaction) REQUIRE r.reaction_id IS UNIQUE;

CREATE CONSTRAINT paper_doi IF NOT EXISTS
  FOR (p:Paper) REQUIRE p.doi IS UNIQUE;

CREATE CONSTRAINT report_id IF NOT EXISTS
  FOR (rp:Report) REQUIRE rp.report_id IS UNIQUE;


// ----------------------------------------------------------------------------
// 2. Additional indexes for common query patterns
// ----------------------------------------------------------------------------

// Lookup reports by status (e.g., "Original" vs "R1-Enumerated")
CREATE INDEX report_status IF NOT EXISTS
  FOR (rp:Report) ON (rp.status);

// Lookup reports by direction
CREATE INDEX report_direction IF NOT EXISTS
  FOR (rp:Report) ON (rp.direction);


// ----------------------------------------------------------------------------
// 3. Validation queries — run these and sanity-check the numbers
// ----------------------------------------------------------------------------

// Node counts
MATCH (m:Molecule) RETURN 'Molecules' AS label, count(m) AS count;
MATCH (r:Reaction) RETURN 'Reactions' AS label, count(r) AS count;
MATCH (rp:Report) RETURN 'Reports' AS label, count(rp) AS count;
MATCH (p:Paper) RETURN 'Papers' AS label, count(p) AS count;

// Relationship counts
MATCH ()-[r:IS_REACTANT]->() RETURN 'IS_REACTANT' AS type, count(r) AS count;
MATCH ()-[r:YIELDS]->() RETURN 'YIELDS' AS type, count(r) AS count;
MATCH ()-[r:HAS_REPORT]->() RETURN 'HAS_REPORT' AS type, count(r) AS count;
MATCH ()-[r:REPORTED_IN]->() RETURN 'REPORTED_IN' AS type, count(r) AS count;

// Spot check: show a few complete paths (Molecule → Reaction → Molecule → Paper)
MATCH (reactant:Molecule)-[:IS_REACTANT]->(rxn:Reaction)-[:YIELDS]->(product:Molecule),
      (rxn)-[:HAS_REPORT]->(rpt:Report)-[:REPORTED_IN]->(paper:Paper)
RETURN reactant.wl_hash AS reactant,
       rxn.reaction_id AS reaction,
       product.wl_hash AS product,
       rpt.status AS status,
       paper.doi AS doi
LIMIT 5;

// Key metric: molecules that appear as BOTH reactant and product
// (these are the "bridge" molecules that enable multi-step route planning)
MATCH (m:Molecule)-[:IS_REACTANT]->(:Reaction)
WHERE EXISTS { (m)<-[:YIELDS]-(:Reaction) }
RETURN count(m) AS bridge_molecules;

// Distribution: how many reactions per paper?
MATCH (p:Paper)<-[:REPORTED_IN]-(:Report)<-[:HAS_REPORT]-(r:Reaction)
RETURN p.doi AS doi, count(DISTINCT r) AS reactions
ORDER BY reactions DESC
LIMIT 10;

