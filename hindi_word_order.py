"""
Hindi Word Order Distribution Analyzer
CoNLL format | Paninian Grammar (HDTB/EMILLE style)

Column layout (0-indexed):
  0: local token ID (restarts per sentence)
  1: (same as 0 in this dataset)
  2: form
  3: lemma
  4: coarse POS
  5: fine POS
  6: morph features
  7: head (local token ID; 0 = root)
  8: dependency relation (deprel)
  9, 10: unused

Key design decisions (empirically verified on this dataset):
  - Main verb (V): token with deprel == 'main' AND head == '0' AND POS == 'VM'
  - When root is CC (coordinator), find VM children via deprel == 'ccof' — the
    FIRST ccof VM child is treated as the main clause verb for word order purposes.
  - Subject (S): deprel ∈ {k1, k1u, ras-k1} attached to the main verb index.
    'ras-k1' covers ergative subjects (e.g. with postposition 'ne').
  - Object  (O): deprel ∈ {k2, k2p} attached to the main verb index.
  - k1s is intentionally excluded: it marks the subject of conjunct verbs,
    not the main predicate, and would inflate subject counts.
  - k2s, k2u are excluded: too rare and semantically distinct.
  - VAUX children of VM are NOT used for positioning — the VM itself anchors V.
    (Confirmed: VM always precedes its VAUX in this dataset.)
  - Pro-drop sentences (missing k1) are counted separately, not discarded.
"""

import sys
from collections import Counter, defaultdict


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUBJECT_DEPRELS = {'k1', 'k1u', 'ras-k1'}
OBJECT_DEPRELS  = {'k2', 'k2p'}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_conll(filepath: str) -> list[list[dict]]:
    """Parse a CoNLL file into a list of sentences.
    Each sentence is a list of token dicts."""
    sentences = []
    current = []
    with open(filepath, encoding='utf-8') as fh:
        for raw_line in fh:
            line = raw_line.rstrip('\n')
            if not line.strip():
                if current:
                    sentences.append(current)
                    current = []
                continue
            parts = line.split('\t')
            if len(parts) < 9:
                continue
            current.append({
                'id':     parts[0],   # local token ID (string)
                'form':   parts[2],
                'pos':    parts[4],
                'head':   parts[7],   # head local ID (string; '0' = root)
                'deprel': parts[8],
            })
    if current:
        sentences.append(current)
    return sentences


# ---------------------------------------------------------------------------
# Main verb resolution
# ---------------------------------------------------------------------------

def find_main_verb(sentence: list[dict]) -> dict | None:
    """
    Return the main verb token for word-order analysis.

    Strategy:
      1. Look for token with head=='0', POS=='VM', deprel=='main'  → ideal case
      2. If root is CC (coordinator), descend to its first VM child
         with deprel=='ccof' — this is the main clause verb.
      3. If root is VM but deprel != 'main', still accept it (annotation quirk).
      4. Otherwise return None (sentence is not analysable for SOV).
    """
    id_map = {t['id']: t for t in sentence}

    # Find all root-attached tokens
    roots = [t for t in sentence if t['head'] == '0']
    if not roots:
        return None

    root = roots[0]  # typically one root per sentence

    # Case 1: Root is VM → direct main verb
    if root['pos'] == 'VM':
        return root

    # Case 2: Root is CC → find first VM ccof child
    if root['pos'] == 'CC':
        ccof_vms = [
            t for t in sentence
            if t['head'] == root['id'] and t['deprel'] == 'ccof' and t['pos'] == 'VM'
        ]
        if ccof_vms:
            # Take the ccof VM with the smallest token ID (first in sentence)
            ccof_vms.sort(key=lambda t: int(t['id']))
            return ccof_vms[0]
        return None

    # Case 3: Root is anything else (NN, PRP, etc.) → not analysable
    return None


# ---------------------------------------------------------------------------
# Argument resolution
# ---------------------------------------------------------------------------

def find_argument(sentence: list[dict], verb_id: str, deprel_set: set) -> dict | None:
    """Return the first token that is a direct dependent of verb_id with
    a deprel in deprel_set, ordered by token position."""
    candidates = [
        t for t in sentence
        if t['head'] == verb_id and t['deprel'] in deprel_set
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda t: int(t['id']))
    return candidates[0]


# ---------------------------------------------------------------------------
# Word order computation
# ---------------------------------------------------------------------------

def get_order_string(s_id: str | None, o_id: str | None, v_id: str) -> str:
    """Given token IDs (or None), return the order label."""
    components = [('V', int(v_id))]
    if s_id:
        components.append(('S', int(s_id)))
    if o_id:
        components.append(('O', int(o_id)))
    components.sort(key=lambda x: x[1])
    return ''.join(c[0] for c in components)


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def analyze(filepath: str) -> None:
    print(f"Loading: {filepath}\n")
    sentences = parse_conll(filepath)
    print(f"Total sentences: {len(sentences):,}\n")

    # Counters
    order_counter      = Counter()   # full SOV/SVO/etc
    no_verb            = 0           # no analysable main verb found
    has_verb           = 0
    has_s              = 0
    has_o              = 0
    has_s_and_o        = 0
    root_type_counter  = Counter()   # what POS is at root

    # Store examples for display
    examples = defaultdict(list)

    for sent in sentences:
        # --- Root type stats ---
        roots = [t for t in sent if t['head'] == '0']
        if roots:
            root_type_counter[roots[0]['pos']] += 1

        # --- Find main verb ---
        verb = find_main_verb(sent)
        if verb is None:
            no_verb += 1
            continue
        has_verb += 1

        v_id = verb['id']

        # --- Find subject and object ---
        subj = find_argument(sent, v_id, SUBJECT_DEPRELS)
        obj  = find_argument(sent, v_id, OBJECT_DEPRELS)

        if subj:
            has_s += 1
        if obj:
            has_o += 1
        if subj and obj:
            has_s_and_o += 1

        # --- Compute order ---
        s_id = subj['id'] if subj else None
        o_id = obj['id']  if obj  else None
        order = get_order_string(s_id, o_id, v_id)
        order_counter[order] += 1

        # Save up to 3 examples per order
        if len(examples[order]) < 3:
            words = ' '.join(t['form'] for t in sent if t['pos'] != 'SYM')
            highlight = {
                'S': subj['form'] if subj else '—',
                'O': obj['form']  if obj  else '—',
                'V': verb['form'],
            }
            examples[order].append((words[:80], highlight))

    # ---------------------------------------------------------------------------
    # Report
    # ---------------------------------------------------------------------------

    print("=" * 65)
    print("  WORD ORDER DISTRIBUTION — Hindi EMILLE Spoken Corpus")
    print("=" * 65)

    print(f"\n{'SENTENCE OVERVIEW':}")
    print(f"  Total sentences              : {len(sentences):>7,}")
    print(f"  With analysable main verb    : {has_verb:>7,}  ({100*has_verb/len(sentences):.1f}%)")
    print(f"  No analysable main verb      : {no_verb:>7,}  ({100*no_verb/len(sentences):.1f}%)")
    print(f"  (Of analysable) with Subject : {has_s:>7,}  ({100*has_s/has_verb:.1f}%)")
    print(f"  (Of analysable) with Object  : {has_o:>7,}  ({100*has_o/has_verb:.1f}%)")
    print(f"  (Of analysable) with S and O : {has_s_and_o:>7,}  ({100*has_s_and_o/has_verb:.1f}%)")

    print(f"\n{'ROOT POS DISTRIBUTION (top 8)':}")
    for pos, cnt in root_type_counter.most_common(8):
        bar = '█' * int(30 * cnt / len(sentences))
        print(f"  {pos:<8} {cnt:>6,}  {bar}")

    print(f"\n{'FULL WORD ORDER DISTRIBUTION':}")
    print(f"  {'Order':<10} {'Count':>7}  {'% of analysable':>16}  {'% of all':>10}")
    print(f"  {'-'*55}")
    total_order = sum(order_counter.values())
    for order, cnt in order_counter.most_common():
        pct_analysable = 100 * cnt / has_verb
        pct_all        = 100 * cnt / len(sentences)
        bar = '█' * int(25 * cnt / has_verb)
        print(f"  {order:<10} {cnt:>7,}  {pct_analysable:>14.1f}%  {pct_all:>8.1f}%  {bar}")

    # Summarised S-O-V table (only sentences with all 3)
    print(f"\n{'SOV-ONLY BREAKDOWN (sentences with S, O, and V)':}")
    sov_orders = {k: v for k, v in order_counter.items() if len(k) == 3}
    sov_total  = sum(sov_orders.values())
    print(f"  (Base = {sov_total:,} sentences with all three arguments)\n")
    for order, cnt in sorted(sov_orders.items(), key=lambda x: -x[1]):
        pct = 100 * cnt / sov_total if sov_total else 0
        bar = '█' * int(30 * cnt / sov_total) if sov_total else ''
        print(f"  {order}  {cnt:>6,}  ({pct:5.1f}%)  {bar}")

    # Pro-drop summary
    sv_count = order_counter.get('SV', 0) + order_counter.get('VS', 0)
    ov_count = order_counter.get('OV', 0) + order_counter.get('VO', 0)
    v_only   = order_counter.get('V',  0)
    print(f"\n{'ARGUMENT OMISSION SUMMARY':}")
    print(f"  S+V only (no object, transitive dropped / intransitive): {sv_count:,}")
    print(f"  O+V only (subject pro-dropped):                          {ov_count:,}")
    print(f"  V only   (both S and O absent):                          {v_only:,}")

    # Examples
    print(f"\n{'EXAMPLES PER ORDER PATTERN':}")
    for order, cnt in order_counter.most_common():
        print(f"\n  [{order}]  ({cnt:,} sentences)")
        for words, hl in examples[order]:
            print(f"    S={hl['S']}  O={hl['O']}  V={hl['V']}")
            print(f"    {words}{'...' if len(words)==80 else ''}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/uploads/emille_spoken_parsed.txt'
    analyze(path)
