# BEM to LLM Format Converter

Convert Bond-Electron Matrices (BEM) to compressed adjacency list format for LLM reaction prediction.

## Files

- **`bem_converter.py`** - Clean Python module with simple API for programmatic use
- **`bem_to_llm_format.py`** - Full command-line tool with YARP integration

## Output Format

The compressed adjacency list format follows this schema:

```
Schema: ID-neighbors bond:1=default,^=dative,==dbl,#=trpl /e=valence(default 0)
```

### Examples

```
C0-C1=,H4,H5 C1-C2,O3/4= C2-H6,H7,H8
```

This represents:
- **C0** connected to: C1 (double bond `=`), H4 (single), H5 (single)
- **C1** connected to: C2 (single), O3 (double bond `=`, O3 has 4 valence electrons `/4`)
- **C2** connected to: H6, H7, H8 (all single bonds)

### Bond Symbols
| Symbol | Meaning |
|--------|---------|
| (none) | Single bond (implicit) |
| `^` | Dative bond (order 0) |
| `=` | Double bond |
| `#` | Triple bond |
| `:N` | Higher order (N > 3) |

### Valence Notation
- `/e` suffix indicates valence electrons
- Default is 0 (not shown)
- Example: `O3/4` means oxygen with 4 lone pair electrons

## Usage

### Option 1: Python Module (bem_converter.py)

```python
import numpy as np
from bem_converter import bem_to_compressed, create_llm_prompt, create_jsonl_entry

# Your BEM matrix (n_atoms x n_atoms)
bem = np.array([
    [0, 2, 0, 1, 1],  # C0: double to C1, single to H3,H4
    [2, 0, 2, 0, 0],  # C1: double to C0, double to O2
    [0, 2, 0, 0, 0],  # O2: double to C1
    [1, 0, 0, 0, 0],  # H3: single to C0
    [1, 0, 0, 0, 0],  # H4: single to C0
])
elements = ['C', 'C', 'O', 'H', 'H']

# Convert to compressed format
graph_str = bem_to_compressed(bem, elements)
print(graph_str)  # "C0-C1=,H3,H4 C1-O2/4="

# Create full LLM prompt
prompt = create_llm_prompt(graph_str)

# Create JSONL entry for batch processing
entry = create_jsonl_entry(graph_str, source="my_molecule")
```

### Option 2: Command Line (bem_to_llm_format.py)

Requires YARP installation (metal_ligand package).

```bash
# From XYZ file
python bem_to_llm_format.py molecule.xyz --charge 0

# Multiple files to JSONL
python bem_to_llm_format.py mol1.xyz mol2.xyz -o predictions.jsonl

# Graph only (no prompt)
python bem_to_llm_format.py molecule.xyz --graph-only

# With reaction class (single-class mode)
python bem_to_llm_format.py molecule.xyz --prompt-type single --rxn-class "Oxidation"

# From SMILES (requires RDKit)
python bem_to_llm_format.py --smiles "CCO" --charge 0
```

### Option 3: Using with YARP directly

```python
import sys
sys.path.append('/home/li1724/metal_ligand_pkg_clean/')
from metal_ligand.yarp_helpers import silent_yarpecule
import numpy as np
from bem_converter import bem_to_compressed, create_jsonl_entry

# Generate BEM from XYZ file
y = silent_yarpecule('molecule.xyz', charge=0, canon=False)
bem = y.bond_mats[0].astype(np.int32)

# Get elements from XYZ
with open('molecule.xyz') as f:
    lines = f.readlines()
    n_atoms = int(lines[0])
    elements = [line.split()[0] for line in lines[2:2+n_atoms]]

# Convert to LLM format
graph_str = bem_to_compressed(bem, elements)
entry = create_jsonl_entry(graph_str, source='molecule.xyz')

# Save to JSONL
import json
with open('predictions.jsonl', 'w') as f:
    f.write(json.dumps(entry) + '\n')
```

## Response Format

The LLM will output bond changes in this format:

```
ID1-ID2:b>a;ID3-ID4:b>a;...
```

Where:
- `b` = before bond order (n=NaN/none, 0, 1, 2, 3)
- `a` = after bond order

### Parsing Responses

```python
from bem_converter import parse_response

response = "C0-O1:n>1;C2-C3:1>n"
changes = parse_response(response)

for change in changes:
    print(f"{change['atom1']}-{change['atom2']}: {change['before']} -> {change['after']}")
    if change['is_forming']:
        print("  (bond forming)")
    if change['is_breaking']:
        print("  (bond breaking)")
```

## Integration with YARP Verification Workflow

This converter is designed to integrate with the YARP-based reaction verification workflow:

1. **Input**: XYZ structure
2. **YARP**: Generate BEM using `silent_yarpecule`
3. **Convert**: Use `bem_to_compressed` to create LLM-ready format
4. **Predict**: Send to LLM for reactive site prediction
5. **Verify**: Compare LLM predictions with YARP-computed BEM changes

## Dependencies

### For bem_converter.py (minimal)
- numpy

### For bem_to_llm_format.py (full)
- numpy
- metal_ligand package (YARP)
- rdkit (optional, for SMILES support)

## Notes

1. **Atom Indexing**: Atoms are indexed starting from 0 (e.g., C0, C1, H2)
2. **Valence Electrons**: Only non-zero values are annotated
3. **Bond Direction**: Each bond appears once, listed under the atom with smaller sort key
4. **Isolated Atoms**: Atoms with no bonds appear at the end of the graph string

