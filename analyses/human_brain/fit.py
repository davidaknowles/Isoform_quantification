"""
Human-brain atlas fits: the mouse-brain fit (analyses/mouse_brain/fit.py: SR gene profiles, LR_bulk, joint design_gene
with bulk long-read libraries as mixtures over cell classes) with the human cortex classes of make_groups.py. One
region (Cortex): Allen SMART-seq v4 subclass groups (default: cingulate and motor cortex nuclei, make_groups.py) are
short-read units of their class, and the
ENCODE dorsolateral prefrontal cortex PacBio libraries are mixtures over the classes.

Run: python analyses/human_brain/fit.py <libraries.pkl> <out_dir> [ct_sd] [composition.tsv | -] [key=value ...]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mouse_brain"))
import fit as F  # noqa: E402

F.LINEAGE = {"glutamatergic": "neuron", "GABAergic": "neuron", "astrocyte": "glia", "oligodendrocyte": "glia",
             "OPC": "glia", "microglia": "immune", "endothelial": "vascular"}

if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if "=" not in a]
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    F.main(*pos[:2], *(float(x) for x in pos[2:3]), *pos[3:4], **kw)
