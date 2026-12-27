"""Frozen development filters. Apply only inside the candidate hybrid."""
import re

def tighten(h, risks):
    h = h.lower()
    out = set(risks)
    if not re.search('\\b(delay|disrupt|clos|block|congest|grounded|sunken|sink|salvage|collision|aground|spill|safety zone|restriction|draft|draught|suspend|boarded|seized|taking control|taken control|hijack|attack|fire|shutdown|divert|stranded|strike)', h):
        out.discard('shipping')
    stripped = re.sub('\\b(navy pier|military authorities|military officials|military spokesperson)\\b', '', h)
    if not re.search('\\b(deploy|exercis|drill|training|strike|military presence|mobiliz|munition|warship|conscription|military aid|military base|military buildup|combat|troops|invasion|offensive|airstrike|military expansion|military spending|army.{0,30}closed)', stripped):
        out.discard('military')
    if re.search('\\b(civil aircraft|civilian air traffic|aircraft engaged in .*flight operations)\\b', h) and re.search('\\b(threat|tensions|hazard)\\b', h):
        out.discard('military')
    return out
