import numpy as np
from typing import List, Dict, Tuple

try:
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem import Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("Warning: RDKit not available. Using basic element mapping.")

class MoleculeFeaturizer:
    def __init__(self):
        """Initialize the molecule featurizer with comprehensive element mapping."""
        if RDKIT_AVAILABLE:
            # Use RDKit's periodic table for comprehensive element mapping
            self.element_map = self._create_rdkit_element_map()
            self.atomic_mass_map = self._create_rdkit_atomic_mass_map()
        else:
            # Fallback to basic mapping if RDKit is not available
            self.element_map = {
                'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
                'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
                'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Br': 35, 'I': 53
            }
            self.atomic_mass_map = {
                'H': 1.008, 'He': 4.003, 'Li': 6.941, 'Be': 9.012, 'B': 10.811, 'C': 12.011, 
                'N': 14.007, 'O': 15.999, 'F': 18.998, 'Ne': 20.180, 'Na': 22.990, 'Mg': 24.305,
                'Al': 26.982, 'Si': 28.085, 'P': 30.974, 'S': 32.065, 'Cl': 35.453, 'Ar': 39.948,
                'K': 39.098, 'Ca': 40.078, 'Br': 79.904, 'I': 126.904
            }
        
        # Create electronegativity map (Pauling scale)
        self.electronegativity_map = self._create_electronegativity_map()
        
        # Create metal atomic numbers set
        self.metal_atomic_nums = self._create_metal_set()
    
    def _create_rdkit_element_map(self) -> Dict[str, int]:
        """Create comprehensive element mapping using RDKit's periodic table."""
        element_map = {}
        
        # Get all elements from RDKit's periodic table
        for atomic_num in range(1, 119):  # Elements 1-118 (up to Oganesson)
            try:
                element_symbol = Chem.GetPeriodicTable().GetElementSymbol(atomic_num)
                element_map[element_symbol] = atomic_num
            except:
                # Skip elements that RDKit doesn't recognize
                continue
        
        # Add common alternative names and isotopes
        element_map.update({
            # Common alternative names
            'D': 1,  # Deuterium
            'T': 1,  # Tritium
            # Add any other common variations
        })
        
        return element_map

    def _create_rdkit_atomic_mass_map(self) -> Dict[str, float]:
        """Create comprehensive atomic mass mapping using RDKit's periodic table."""
        atomic_mass_map = {}
        
        # Get atomic masses from RDKit's periodic table
        for atomic_num in range(1, 119):  # Elements 1-118 (up to Oganesson)
            try:
                element_symbol = Chem.GetPeriodicTable().GetElementSymbol(atomic_num)
                atomic_mass = Chem.GetPeriodicTable().GetAtomicWeight(atomic_num)
                atomic_mass_map[element_symbol] = atomic_mass
            except:
                # Skip elements that RDKit doesn't recognize
                continue
        
        # Add common alternative names and isotopes
        atomic_mass_map.update({
            # Common alternative names
            'D': 2.014,  # Deuterium
            'T': 3.016,  # Tritium
            # Add any other common variations
        })
        
        return atomic_mass_map
    
    def _create_electronegativity_map(self) -> Dict[int, float]:
        """Create electronegativity mapping by atomic number (Pauling scale)."""
        # Pauling electronegativity values (common elements for metalorganics)
        en_map = {
        1: 2.20,    # H
        2: 0.0,     # He (Noble gases are often listed as 0 or N/A as they rarely form bonds)
        3: 0.98,    # Li
        4: 1.57,    # Be
        5: 2.04,    # B
        6: 2.55,    # C
        7: 3.04,    # N
        8: 3.44,    # O
        9: 3.98,    # F
        10: 0.0,    # Ne
        11: 0.93,    # Na
        12: 1.31,    # Mg
        13: 1.61,    # Al
        14: 1.90,    # Si
        15: 2.19,    # P
        16: 2.58,    # S
        17: 3.16,    # Cl
        18: 0.0,    # Ar
        19: 0.82,    # K
        20: 1.00,    # Ca
        21: 1.36,    # Sc
        22: 1.54,    # Ti
        23: 1.63,    # V
        24: 1.66,    # Cr
        25: 1.55,    # Mn
        26: 1.83,    # Fe
        27: 1.88,    # Co
        28: 1.91,    # Ni
        29: 1.90,    # Cu
        30: 1.65,    # Zn
        31: 1.81,    # Ga
        32: 2.01,    # Ge
        33: 2.18,    # As
        34: 2.55,    # Se
        35: 2.96,    # Br
        36: 3.00,    # Kr
        37: 0.82,    # Rb
        38: 0.95,    # Sr
        39: 1.22,    # Y
        40: 1.33,    # Zr
        41: 1.60,    # Nb
        42: 2.16,    # Mo
        43: 1.90,    # Tc
        44: 2.20,    # Ru
        45: 2.28,    # Rh
        46: 2.20,    # Pd
        47: 1.93,    # Ag
        48: 1.69,    # Cd
        49: 1.78,    # In
        50: 1.96,    # Sn
        51: 2.05,    # Sb
        52: 2.10,    # Te
        53: 2.66,    # I
        54: 2.60,    # Xe
        55: 0.79,    # Cs
        56: 0.89,    # Ba
        57: 1.10,    # La
        58: 1.12,    # Ce
        59: 1.13,    # Pr
        60: 1.14,    # Nd
        61: 1.13,    # Pm (Estimated)
        62: 1.17,    # Sm
        63: 1.20,    # Eu (Estimated)
        64: 1.20,    # Gd
        65: 1.22,    # Tb
        66: 1.23,    # Dy
        67: 1.24,    # Ho
        68: 1.24,    # Er
        69: 1.25,    # Tm
        70: 1.10,    # Yb (Estimated)
        71: 1.27,    # Lu
        72: 1.30,    # Hf
        73: 1.50,    # Ta
        74: 2.36,    # W
        75: 1.90,    # Re
        76: 2.20,    # Os
        77: 2.20,    # Ir
        78: 2.28,    # Pt
        79: 2.54,    # Au
        80: 2.00,    # Hg
        81: 1.62,    # Tl
        82: 2.33,    # Pb
        83: 2.02,    # Bi
        84: 2.00,    # Po
        85: 2.20,    # At
        86: 0.0,    # Rn
        87: 0.70,    # Fr
        88: 0.89,    # Ra
        89: 1.10,    # Ac
        90: 1.30,    # Th
        91: 1.50,    # Pa
        92: 1.38,    # U
        93: 1.36,    # Np
        94: 1.28,    # Pu
        95: 1.30,    # Am
        96: 1.30,    # Cm
        97: 1.30,    # Bk
        98: 1.30,    # Cf
        99: 1.30,    # Es
        100: 1.30,    # Fm
        101: 1.30,   # Md
        102: 1.30,   # No
        103: 1.30,   # Lr
        # Values for Z > 103 are often estimated or theoretical, or N/A
        104: 0.0,    # Rf
        105: 0.0,    # Db
        106: 0.0,    # Sg
        107: 0.0,    # Bh
        108: 0.0,    # Hs
        109: 0.0,    # Mt
        110: 0.0,    # Ds
        111: 0.0,    # Rg
        112: 0.0,    # Cn
        113: 0.0,    # Nh
        114: 0.0,    # Fl
        115: 0.0,    # Mc
        116: 0.0,    # Lv
        117: 0.0,    # Ts
        118: 0.0     # Og
    }
        return en_map
    
    def _get_electronegativity(self, atomic_num: int) -> float:
        """Get electronegativity for an atomic number, default to 2.0 if unknown."""
        return self.electronegativity_map.get(atomic_num, 2.0)
    
    def _create_metal_set(self) -> set:
        """Create set of atomic numbers that are metals (for metal-ligand bond detection)."""
        # Common metals in metalorganic chemistry
        metal_nums = {
            # Alkali metals
            3, 11, 19, 37, 55, 87,  # Li, Na, K, Rb, Cs, Fr
            # Alkaline earth metals
            4, 12, 20, 38, 56, 88,  # Be, Mg, Ca, Sr, Ba, Ra
            # Transition metals (Groups 3-12)
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  # Sc-Zn
            39, 40, 41, 42, 43, 44, 45, 46, 47, 48,  # Y-Cd
            72, 73, 74, 75, 76, 77, 78, 79, 80,      # Hf-Hg
            # Lanthanides
            57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71,
            # Actinides
            89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103,
            # Post-transition metals
            13, 31, 49, 50, 81, 82, 83, 84,  # Al, Ga, In, Sn, Tl, Pb, Bi, Po
        }
        return metal_nums
    
    def _is_metal(self, atomic_num: int) -> bool:
        """Check if an atomic number corresponds to a metal."""
        return atomic_num in self.metal_atomic_nums
    
    def _build_rdkit_molecule(self, atoms: List[Dict], bonds: List[Dict]) -> 'Chem.Mol':
        """
        Build an RDKit molecule object from atoms and bonds dictionaries.
        
        Args:
            atoms: List of atom dictionaries with 'el' and 'id' keys
            bonds: List of bond dictionaries with 'i', 'j', and 'order' keys
            
        Returns:
            RDKit molecule object, or None if RDKit is not available or construction fails
        """
        if not RDKIT_AVAILABLE:
            return None
        
        try:
            # Create a new molecule
            mol = Chem.RWMol()
            
            # Create atom ID to RDKit atom index mapping
            atom_id_to_idx = {}
            
            # Add atoms
            for atom in atoms:
                element = atom.get('el', '')
                if not element:
                    continue
                
                atomic_num = self.element_map.get(element, 0)
                if atomic_num == 0:
                    continue
                
                rdkit_atom = Chem.Atom(atomic_num)
                atom_idx = mol.AddAtom(rdkit_atom)
                atom_id_to_idx[atom.get('id', '')] = atom_idx
            
            # Add bonds
            for bond in bonds:
                atom_i_id = bond.get('i', '')
                atom_j_id = bond.get('j', '')
                order = bond.get('order')
                
                if atom_i_id not in atom_id_to_idx or atom_j_id not in atom_id_to_idx:
                    continue
                
                idx_i = atom_id_to_idx[atom_i_id]
                idx_j = atom_id_to_idx[atom_j_id]
                
                # Convert bond order: 0=dative, 1=single, 2=double, 3=triple
                if order is None or np.isnan(order):
                    continue
                
                bond_order = int(order)
                if bond_order == 0:
                    # Dative bond - RDKit doesn't have native support, use single
                    mol.AddBond(idx_i, idx_j, Chem.BondType.SINGLE)
                elif bond_order == 1:
                    mol.AddBond(idx_i, idx_j, Chem.BondType.SINGLE)
                elif bond_order == 2:
                    mol.AddBond(idx_i, idx_j, Chem.BondType.DOUBLE)
                elif bond_order == 3:
                    mol.AddBond(idx_i, idx_j, Chem.BondType.TRIPLE)
            
            # Convert to regular molecule and sanitize
            mol = mol.GetMol()
            try:
                Chem.SanitizeMol(mol)
            except:
                # If sanitization fails, return unsanitized molecule
                # Ring detection should still work
                pass
            
            return mol
        except Exception as e:
            # If molecule construction fails, return None
            return None
    
    def _get_ring_info(self, atoms: List[Dict], bonds: List[Dict]) -> Dict[str, bool]:
        """
        Get ring information for each atom using RDKit.
        
        Args:
            atoms: List of atom dictionaries with 'id' and 'el' keys
            bonds: List of bond dictionaries with 'i', 'j', and 'order' keys
            
        Returns:
            Dictionary mapping atom IDs to is_in_ring boolean values
        """
        ring_info = {}
        
        if not RDKIT_AVAILABLE:
            # If RDKit not available, return all False
            for atom in atoms:
                ring_info[atom.get('id', '')] = False
            return ring_info
        
        # Build RDKit molecule
        mol = self._build_rdkit_molecule(atoms, bonds)
        
        if mol is None:
            # If molecule construction failed, return all False
            for atom in atoms:
                ring_info[atom.get('id', '')] = False
            return ring_info
        
        try:
            # Get ring information
            ring_info_rdkit = mol.GetRingInfo()
            
            # Create atom ID to RDKit atom index mapping
            # Since we add atoms in order, the index should match
            atom_id_to_idx = {}
            for i, atom in enumerate(atoms):
                element = atom.get('el', '')
                if not element:
                    continue
                atomic_num = self.element_map.get(element, 0)
                if atomic_num == 0:
                    continue
                # Match by position (atoms added in same order)
                if i < mol.GetNumAtoms():
                    atom_id_to_idx[atom.get('id', '')] = i
            
            # Check if each atom is in a ring
            for atom in atoms:
                atom_id = atom.get('id', '')
                if atom_id in atom_id_to_idx:
                    rdkit_idx = atom_id_to_idx[atom_id]
                    # Check if atom is in any ring (NumAtomRings > 0 means it's in at least one ring)
                    is_in_ring = ring_info_rdkit.NumAtomRings(rdkit_idx) > 0
                    ring_info[atom_id] = is_in_ring
                else:
                    ring_info[atom_id] = False
        except Exception:
            # If ring detection fails, return all False
            for atom in atoms:
                ring_info[atom.get('id', '')] = False
        
        return ring_info
    
    def _calculate_coordination_numbers(self, bonds: List[Dict], atoms: List[Dict]) -> Dict[str, int]:
        """Calculate coordination number (number of bonds) for each atom."""
        coord_counts = {}
        
        # Initialize all atoms to 0
        for atom in atoms:
            atom_id = atom.get('id', '')
            coord_counts[atom_id] = 0
        
        # Count bonds for each atom
        for bond in bonds:
            atom_i = bond.get('i', '')
            atom_j = bond.get('j', '')
            if atom_i in coord_counts:
                coord_counts[atom_i] += 1
            if atom_j in coord_counts:
                coord_counts[atom_j] += 1
        
        return coord_counts
    
    def create_edge_list(self, bonds: List[Dict]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create edge list from bond data.
        
        Args:
            bonds: List of bond dictionaries with 'src' and 'dst' keys
            
        Returns:
            Tuple of (source_nodes, destination_nodes) arrays
        """
        sources = []
        destinations = []
        
        for bond in bonds:
            src = bond.get('src', 0)
            dst = bond.get('dst', 0)
            sources.append(src)
            destinations.append(dst)
            
            # Add reverse edge for undirected graph
            sources.append(dst)
            destinations.append(src)
        
        return np.array(sources), np.array(destinations)
    
    def create_node_features(self, atoms: List[Dict], bonds: List[Dict] = None) -> np.ndarray:
        """
        Create comprehensive node features from atom data.
        
        Features (length 8):
        1. Atomic number (raw integer, will be embedded in the model)
        2. Valence electrons
        3. Atomic mass (normalized)
        4-7. Neighbor counts for C, N, O, H
        8. Is in ring (binary flag)
        
        Args:
            atoms: List of atom dictionaries with 'el' and 'e' keys
            bonds: List of bond dictionaries for neighbor count calculation
            
        Returns:
            numpy array of shape (n_atoms, 8) with first element as raw atomic number
        """
        features = []
        
        # Create atom ID mapping for neighbor count calculation
        atom_id_map = {atom['id']: i for i, atom in enumerate(atoms)} if atoms else {}
        
        # Get ring information using RDKit
        ring_info = self._get_ring_info(atoms, bonds) if bonds else {}
        
        for i, atom in enumerate(atoms):
            atom_features = []
            
            # Basic element information
            element = atom.get('el')
            valence = atom.get('e')
            
            # Validate required atom data
            if not element:
                raise ValueError(f"Atom {atom.get('id', 'unknown')} is missing required 'el' (element) field")
            
            if valence is None:
                raise ValueError(f"Atom {atom.get('id', 'unknown')} is missing required 'e' (valence electrons) field")
            
            # 1. Raw atomic number (integer, NOT one-hot encoded)
            atomic_number = self.element_map.get(element, 0)
            atom_features.append(float(atomic_number))  # Keep as float for tensor compatibility
            
            # 2. Valence electrons (scalar)
            atom_features.append(float(valence))
            
            # 3. Atomic mass (scalar, normalized by 100 for better numerical stability)
            atomic_mass = self.atomic_mass_map.get(element, 0.0)
            atom_features.append(atomic_mass / 100.0)  # Normalize to ~[0, 3] range
            
            # 4-7. Neighbor counts for C, N, O, H (4 scalars)
            neighbor_counts = self._calculate_neighbor_counts(atom, bonds, atom_id_map, atoms)
            atom_features.extend(neighbor_counts)
            
            # 8. Is in ring (binary flag)
            atom_id = atom.get('id', '')
            is_in_ring = ring_info.get(atom_id, False)
            atom_features.append(1.0 if is_in_ring else 0.0)
            
            features.append(atom_features)
        
        return np.array(features, dtype=np.float32)
    
    def _calculate_neighbor_counts(self, atom: Dict, bonds: List[Dict], atom_id_map: Dict[str, int], atoms: List[Dict] = None) -> List[float]:
        """Calculate neighbor counts for C, N, O, H atoms."""
        if not bonds or not atom_id_map:
            return [0.0, 0.0, 0.0, 0.0]  # [C_count, N_count, O_count, H_count]
        
        atom_id = atom.get('id', '')
        if atom_id not in atom_id_map:
            return [0.0, 0.0, 0.0, 0.0]
        
        neighbor_elements = []
        for bond in bonds:
            if bond.get('i') == atom_id:
                # Find the other atom in this bond
                other_atom_id = bond.get('j', '')
                if other_atom_id in atom_id_map and atoms:
                    # Look up the element of the other atom
                    other_atom_idx = atom_id_map[other_atom_id]
                    if other_atom_idx < len(atoms):
                        other_element = atoms[other_atom_idx].get('el')
                        if not other_element:
                            raise ValueError(f"Neighbor atom {other_atom_id} is missing required 'el' (element) field")
                        neighbor_elements.append(other_element)
            elif bond.get('j') == atom_id:
                other_atom_id = bond.get('i', '')
                if other_atom_id in atom_id_map and atoms:
                    other_atom_idx = atom_id_map[other_atom_id]
                    if other_atom_idx < len(atoms):
                        other_element = atoms[other_atom_idx].get('el')
                        if not other_element:
                            raise ValueError(f"Neighbor atom {other_atom_id} is missing required 'el' (element) field")
                        neighbor_elements.append(other_element)
        
        # Count C, N, O, H neighbors
        c_count = sum(1 for el in neighbor_elements if el == 'C')
        n_count = sum(1 for el in neighbor_elements if el == 'N')
        o_count = sum(1 for el in neighbor_elements if el == 'O')
        h_count = sum(1 for el in neighbor_elements if el == 'H')
        
        return [float(c_count), float(n_count), float(o_count), float(h_count)]
    
    
    
    def create_edge_features(self, bonds: List[Dict], atoms: List[Dict] = None) -> np.ndarray:
        """
        Create comprehensive edge features from bond data.
        
        Args:
            bonds: List of bond dictionaries with 'i', 'j', and 'order' keys
            atoms: List of atom dictionaries for stereochemistry analysis
            
        Returns:
            numpy array of shape (n_bonds, n_features)
        """
        features = []
        
        # Calculate coordination numbers for all atoms (needed for coordination difference)
        coord_numbers = self._calculate_coordination_numbers(bonds, atoms) if atoms else {}
        
        # Create atom ID to index mapping for looking up atom properties
        atom_id_to_idx = {atom.get('id', ''): i for i, atom in enumerate(atoms)} if atoms else {}
        
        for bond in bonds:
            bond_features = []
            
            # Validate required bond data
            if 'i' not in bond or 'j' not in bond:
                raise ValueError(f"Bond is missing required 'i' or 'j' fields: {bond}")
            
            # Bond order information from JSON
            order = bond.get('order')
            if order is None:
                raise ValueError(f"Bond {bond.get('i', 'unknown')}-{bond.get('j', 'unknown')} is missing required 'order' field")
            
            # One-hot encoding for bond types based on order
            bond_features.append(1.0 if order == 0 else 0.0)  # dative
            bond_features.append(1.0 if order == 1 else 0.0)  # single
            bond_features.append(1.0 if order == 2 else 0.0)  # double
            bond_features.append(1.0 if order == 3 else 0.0)  # triple
            bond_features.append(1.0 if np.isnan(order) else 0.0)  # none
            
            # Electronegativity difference
            if atoms:
                atom_i_id = bond.get('i', '')
                atom_j_id = bond.get('j', '')
                
                # Get atom indices
                atom_i_idx = atom_id_to_idx.get(atom_i_id, -1)
                atom_j_idx = atom_id_to_idx.get(atom_j_id, -1)
                
                if atom_i_idx >= 0 and atom_j_idx >= 0:
                    # Get elements
                    element_i = atoms[atom_i_idx].get('el', '')
                    element_j = atoms[atom_j_idx].get('el', '')
                    
                    # Get atomic numbers
                    atomic_num_i = self.element_map.get(element_i, 0)
                    atomic_num_j = self.element_map.get(element_j, 0)
                    
                    # Get electronegativities
                    en_i = self._get_electronegativity(atomic_num_i)
                    en_j = self._get_electronegativity(atomic_num_j)
                    
                    # Calculate electronegativity difference (normalized by max possible ~3.0)
                    en_diff = abs(en_i - en_j) / 3.0  # Normalize to [0, ~1]
                    bond_features.append(en_diff)
                else:
                    bond_features.append(0.0)  # Default if atoms not found
            else:
                bond_features.append(0.0)  # Default if no atoms provided
            
            # Coordination difference
            if atoms and coord_numbers:
                atom_i_id = bond.get('i', '')
                atom_j_id = bond.get('j', '')
                
                coord_i = coord_numbers.get(atom_i_id, 0)
                coord_j = coord_numbers.get(atom_j_id, 0)
                
                # Calculate coordination difference (normalized by max expected ~8)
                coord_diff = abs(coord_i - coord_j) / 8.0  # Normalize to [0, 1]
                bond_features.append(coord_diff)
            else:
                bond_features.append(0.0)  # Default if no atoms or coordination numbers
            
            # Metal-ligand indicator (1.0 if one atom is metal and other is not, 0.0 otherwise)
            if atoms:
                atom_i_id = bond.get('i', '')
                atom_j_id = bond.get('j', '')
                
                # Get atom indices
                atom_i_idx = atom_id_to_idx.get(atom_i_id, -1)
                atom_j_idx = atom_id_to_idx.get(atom_j_id, -1)
                
                if atom_i_idx >= 0 and atom_j_idx >= 0:
                    # Get elements
                    element_i = atoms[atom_i_idx].get('el', '')
                    element_j = atoms[atom_j_idx].get('el', '')
                    
                    # Get atomic numbers
                    atomic_num_i = self.element_map.get(element_i, 0)
                    atomic_num_j = self.element_map.get(element_j, 0)
                    
                    # Check if one is metal and other is not (metal-ligand bond)
                    is_metal_i = self._is_metal(atomic_num_i)
                    is_metal_j = self._is_metal(atomic_num_j)
                    is_metal_ligand = (is_metal_i and not is_metal_j) or (not is_metal_i and is_metal_j)
                    
                    bond_features.append(1.0 if is_metal_ligand else 0.0)
                else:
                    bond_features.append(0.0)  # Default if atoms not found
            else:
                bond_features.append(0.0)  # Default if no atoms provided
            
            features.append(bond_features)
        
        return np.array(features, dtype=np.float32)
    
    
