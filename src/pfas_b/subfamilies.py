"""Rule-based PFAS subfamily classifier.

Maps each SMILES to one of:
    PFCA           — perfluoroalkyl carboxylic acid (incl. acid + salt forms)
    PFSA           — perfluoroalkyl sulfonic acid (incl. acid + salt forms)
    PFECA          — perfluoroether carboxylic acid (HFPO-DA / GenX family)
    PFESA          — perfluoroether sulfonic acid (F-53B family)
    FTOH           — fluorotelomer alcohol / aliphatic-H telomer
    FTSA           — fluorotelomer sulfonate
    FOSA_FOSE      — perfluorooctane sulfonamide / sulfonamidoethanol
    UVCB_PROFLUO   — non-trivial polyfluorinated structures (catch-all
                     bucket for the long tail)
    OTHER          — anything we cannot classify

Subfamily plus chain-length bucket give the OOD-by-chemistry hold-out
strategy described in plans/PLAN_B_pfas_chemical_foundation_model.md.
"""

from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


SUBFAMILY_ORDER = [
    "PFECA", "PFESA", "FOSA_FOSE", "FTOH", "FTSA",
    "PFCA", "PFSA", "UVCB_PROFLUO", "OTHER",
]


@dataclass
class PFASClassification:
    subfamily: str
    chain_length: int          # max contiguous CF2/CF3 chain
    has_ether_o: bool          # at least one ether O between perfluoro Cs
    has_aliphatic_h_in_chain: bool  # fluorotelomer signal
    has_carboxylate: bool
    has_sulfonate: bool
    has_sulfonamide: bool


def _max_perfluoro_chain(mol: Chem.Mol) -> int:
    """Largest contiguous chain of carbons each bearing >=2 F atoms."""
    cf_idx = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        n_f = sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "F")
        if n_f >= 2:
            cf_idx.append(a.GetIdx())
    cf_set = set(cf_idx)
    if not cf_set:
        return 0
    best = 0
    # BFS from each cf atom
    for start in cf_set:
        seen = {start}
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb in mol.GetAtomWithIdx(cur).GetNeighbors():
                if nb.GetIdx() in cf_set and nb.GetIdx() not in seen:
                    seen.add(nb.GetIdx())
                    stack.append(nb.GetIdx())
        best = max(best, len(seen))
    return best


def _has_ether_between_perfluoros(mol: Chem.Mol) -> bool:
    """Detect an O atom whose two neighbours are both highly fluorinated C."""
    for o in mol.GetAtoms():
        if o.GetSymbol() != "O" or o.GetTotalNumHs() != 0:
            continue
        nbrs = [nb for nb in o.GetNeighbors() if nb.GetSymbol() == "C"]
        if len(nbrs) != 2:
            continue
        fluorinated = [
            sum(1 for nn in c.GetNeighbors() if nn.GetSymbol() == "F") >= 2
            for c in nbrs
        ]
        if all(fluorinated):
            return True
    return False


def _has_aliphatic_h_in_chain(mol: Chem.Mol) -> bool:
    """Fluorotelomer signature: a C bonded to >=1 F and >=1 H, sitting
    adjacent to a fluorinated chain."""
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        n_f = sum(1 for nb in a.GetNeighbors() if nb.GetSymbol() == "F")
        n_h = a.GetTotalNumHs()
        if n_f >= 1 and n_h >= 1:
            # check if adjacent to a heavily-fluorinated carbon
            for nb in a.GetNeighbors():
                if nb.GetSymbol() == "C":
                    nb_f = sum(1 for nn in nb.GetNeighbors()
                                if nn.GetSymbol() == "F")
                    if nb_f >= 2:
                        return True
    return False


def _has_pattern(mol: Chem.Mol, smarts: str) -> bool:
    pat = Chem.MolFromSmarts(smarts)
    return mol.HasSubstructMatch(pat) if pat else False


def classify(smiles: str) -> PFASClassification:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return PFASClassification("OTHER", 0, False, False, False, False, False)

    chain = _max_perfluoro_chain(mol)
    ether = _has_ether_between_perfluoros(mol)
    aliph_h = _has_aliphatic_h_in_chain(mol)

    # Carboxylate / sulfonate / sulfonamide presence
    has_cooh = _has_pattern(mol, "[CX3](=O)[OX2H1,O-]")           # -COOH / -COO-
    has_so3  = _has_pattern(mol, "[SX4](=O)(=O)[OX2H1,O-]")        # -SO3H / -SO3-
    has_so2n = _has_pattern(mol, "[SX4](=O)(=O)[NX3]")             # -SO2-N (sulfonamide)
    # FT alcohol / FT sulfonate
    has_ftoh = _has_pattern(mol, "[CX4]([F])[CX4][CX4]O") or \
               _has_pattern(mol, "C(F)(F)C(C)O") or \
               _has_pattern(mol, "CCO")  # weak; backed by aliph_h flag
    has_fts  = _has_pattern(mol, "[CX4]([F])CC[SX4](=O)(=O)[OX1,OX2H1]")

    # Routing
    if has_so2n and chain >= 4:
        fam = "FOSA_FOSE"
    elif ether and has_so3:
        fam = "PFESA"
    elif ether and has_cooh:
        fam = "PFECA"
    elif aliph_h and has_so3 and chain >= 3:
        fam = "FTSA"
    elif aliph_h and chain >= 3:
        fam = "FTOH"
    elif has_so3 and chain >= 3 and not aliph_h:
        fam = "PFSA"
    elif has_cooh and chain >= 3 and not aliph_h:
        fam = "PFCA"
    elif chain >= 3:
        fam = "UVCB_PROFLUO"
    else:
        fam = "OTHER"

    return PFASClassification(
        subfamily=fam,
        chain_length=chain,
        has_ether_o=ether,
        has_aliphatic_h_in_chain=aliph_h,
        has_carboxylate=has_cooh,
        has_sulfonate=has_so3,
        has_sulfonamide=has_so2n,
    )


def chain_length_bucket(c: int) -> str:
    """Bucket the max perfluoro chain into the field's standard buckets."""
    if c <= 3:
        return "ultrashort (<=C3)"
    if c <= 7:
        return "short (C4-C7)"
    if c <= 10:
        return "long (C8-C10)"
    return "very long (>C10)"
