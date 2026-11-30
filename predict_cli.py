#!/usr/bin/env python3
"""
predict_cli.py — BATATA command-line interface.

Score potato lncRNA sequences for predicted responsiveness to each of the 12
biotic-stress pathogens, from the terminal (no web server needed). Uses the same
trained models and preprocessing as the web application (app.py).

Examples:
    # a FASTA file, table written to stdout
    python predict_cli.py sequences.fa

    # save to a CSV file, only show each sequence's top pathogen
    python predict_cli.py sequences.fa -o results.csv --top

    # a single raw sequence
    python predict_cli.py --sequence ATCGATCG...

    # from stdin
    cat sequences.fa | python predict_cli.py -
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

from src.core import PATHOGENS, load_config, load_models, predict_all, validate

warnings.filterwarnings('ignore')


# ── input parsing ───────────────────────────────────────────────────────────────
def read_fasta(handle):
    """Minimal FASTA parser (id, sequence). Falls back for a single raw sequence."""
    seqid, buf, n = None, [], 0
    for line in handle:
        line = line.rstrip('\n')
        if line.startswith('>'):
            if seqid is not None:
                yield seqid, ''.join(buf)
            n += 1
            seqid = (line[1:].split() or [f'seq{n}'])[0]  # empty header -> seqN
            buf = []
        elif line.strip():
            buf.append(line.strip())
    if seqid is not None:
        yield seqid, ''.join(buf)
    elif buf:  # no header at all: a bare sequence
        yield 'seq1', ''.join(buf)


def gather_inputs(args):
    if args.sequence:
        yield 'seq1', args.sequence
        return
    src = args.input
    if src in (None, '-'):
        yield from read_fasta(sys.stdin)
        return
    p = Path(src)
    if not p.exists():
        print(f'ERROR: input file not found: {src}', file=sys.stderr)
        sys.exit(2)
    with open(p, encoding='utf-8') as fh:
        yield from read_fasta(fh)


# ── main ─────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description='BATATA CLI — predict lncRNA responsiveness to 12 potato biotic-stress pathogens.')
    ap.add_argument('input', nargs='?', default=None,
                    help="FASTA file, or '-' for stdin (omit if using --sequence)")
    ap.add_argument('--sequence', help='a single raw nucleotide sequence')
    ap.add_argument('-o', '--output', help='write CSV to this file (default: stdout)')
    ap.add_argument('--top', action='store_true',
                    help='print only each sequence id + its highest-scoring pathogen')
    ap.add_argument('--min-prob', type=float, default=0.0,
                    help='with --top, only report if the top probability >= this %% (default 0)')
    args = ap.parse_args()
    if args.sequence and args.input:
        ap.error('give either an input file or --sequence, not both')

    info = load_config()
    models, preps = load_models(info)
    if not models:
        print('ERROR: no models loaded. Check models/saved/.', file=sys.stderr)
        sys.exit(1)
    print(f'  {len(models)}/{len(info)} models loaded', file=sys.stderr)

    out_fh = open(args.output, 'w', newline='', encoding='utf-8') if args.output else sys.stdout
    writer = csv.writer(out_fh)
    if args.top:
        writer.writerow(['id', 'length', 'top_pathogen', 'probability_%'])
    else:
        writer.writerow(['id', 'length'] + PATHOGENS + ['top_pathogen', 'top_probability_%'])

    n_ok = n_skip = 0
    for seqid, raw in gather_inputs(args):
        ok, res = validate(raw)
        if not ok:
            print(f'  ⚠ {seqid}: skipped ({res})', file=sys.stderr)
            n_skip += 1
            continue
        seq = res
        probs = predict_all(seq, info, models, preps)
        valid = {p: v for p, v in probs.items() if v is not None}
        top = max(valid, key=valid.get) if valid else '—'
        topv = valid.get(top, 0.0)
        if args.top:
            if topv >= args.min_prob:
                writer.writerow([seqid, len(seq), top, topv])
        else:
            row = [seqid, len(seq)] + ['NA' if probs[p] is None else probs[p]
                                       for p in PATHOGENS] + [top, topv]
            writer.writerow(row)
        n_ok += 1

    if args.output:
        out_fh.close()
    print(f'  done: {n_ok} sequence(s) scored, {n_skip} skipped'
          + (f'  →  {args.output}' if args.output else ''), file=sys.stderr)


if __name__ == '__main__':
    main()
