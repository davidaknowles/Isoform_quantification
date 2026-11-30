"""Allen MTG supertype names (CellTypist Adult_Human_MTG, spaces as "_") to the subclasses and classes of make_groups.py."""

import re

SUBCLASS = [(r"^L2/3_IT|^L6_IT_\d|^L5_IT", "IT"), (r"^L4_IT", "L4 IT"), (r"^L6_IT_Car3", "L5/6 IT Car3"),
            (r"^L5/6_NP", "L5/6 NP"), (r"^L5_ET", "L5 ET"), (r"^L6_CT", "L6 CT"), (r"^L6b", "L6b"),
            (r"^Vip|^Sncg", "VIP"), (r"^Pvalb|^Chandelier", "PVALB"), (r"^Sst", "SST"), (r"^Lamp5", "LAMP5"),
            (r"^Pax6", "PAX6"), (r"^Oligo", "oligodendrocyte"), (r"^Astro", "astrocyte"), (r"^OPC", "OPC"),
            (r"^Micro", "microglia"), (r"^Endo|^VLMC|^Pericyte|^SMC", "endothelial")]
GLUT = {"IT", "L4 IT", "L5/6 IT Car3", "L5/6 NP", "L5 ET", "L6 CT", "L6b"}
GABA = {"VIP", "PVALB", "SST", "LAMP5", "PAX6"}


def cell_class(supertype):
    for pat, s in SUBCLASS:
        if re.search(pat, supertype):
            return "glutamatergic" if s in GLUT else "GABAergic" if s in GABA else s
    return None
