"""
Shared code for app.py, predict_cli.py and src/train.py: k-mer features,
input validation, config/model loading and prediction. Keeping it in one place
guarantees training and serving compute features the same way.
"""
import json
import logging
import sys
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

log = logging.getLogger('batata')

ROOT        = Path(__file__).resolve().parent.parent
MODELS_DIR  = ROOT / 'models' / 'saved'
CONFIG_JSON = ROOT / 'models' / 'best_models_config.json'

MIN_SEQ_LEN = 20
MAX_SEQ_LEN = 50_000  # typical lncRNAs: 200–10,000 nt

PATHOGENS = [
    'Alternaria solani', 'Globodera spp', 'Leptinotarsa decemlineata',
    'Meloidogyne javanica', 'Pectobacterium carotovorum', 'Phytophthora infestans',
    'Potato virus A', 'Potato virus Y', 'Ralstonia solanacearum',
    'Spongospora subterranea', 'Streptomyces scabies', 'Synchytrium endobioticum',
]


# ── features ──────────────────────────────────────────────────────────────────
def kmers(seq: str, k: int) -> dict:
    """Relative frequency of every k-mer in seq."""
    total = len(seq) - k + 1
    if total <= 0:
        return {}
    c = Counter(seq[i:i+k] for i in range(total))
    return {km: v / total for km, v in c.items()}


def kmer_size(kmer_dict) -> int:
    return len(next(iter(kmer_dict)))


def seq_to_vector(sequence: str, kmer_dict) -> np.ndarray:
    # k comes from the vocabulary the model was trained on, so it can never disagree with it
    seq = sequence.upper().replace('U', 'T')
    counts = kmers(seq, kmer_size(kmer_dict))
    return np.array([counts.get(km, 0.0) for km in sorted(kmer_dict)],
                    dtype=np.float32).reshape(1, -1)


# ── input validation ──────────────────────────────────────────────────────────
def validate(raw):
    """Return (True, clean_sequence) or (False, error_message) for ONE sequence."""
    if not isinstance(raw, str) or len(raw) > MAX_SEQ_LEN * 2:
        return False, 'Sequence too long or invalid format.'
    lines = raw.strip().splitlines()
    if sum(l.startswith('>') for l in lines) > 1:
        return False, ('Multiple FASTA records found: submit one sequence at a time '
                       '(use predict_cli.py for batches).')
    seq = ''.join(''.join(l.split()) for l in lines if not l.startswith('>')).upper()
    if not seq:
        return False, 'Empty sequence.'
    if len(seq) < MIN_SEQ_LEN:
        return False, f'Sequence too short (minimum {MIN_SEQ_LEN} nt).'
    if len(seq) > MAX_SEQ_LEN:
        return False, f'Sequence too long (maximum {MAX_SEQ_LEN} nt).'
    invalid = set(seq) - set('ATCGURN')
    if invalid:
        return False, f"Invalid characters: {', '.join(sorted(invalid))}"
    return True, seq


# ── loading ───────────────────────────────────────────────────────────────────
def load_config(path=CONFIG_JSON) -> dict:
    """Per-pathogen info (model_type, f1, other metrics). Missing entries get defaults."""
    default = {'k': '?', 'model_type': '?', 'f1': 0.0}
    try:
        cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        log.warning('could not read %s (%s) — using defaults', path, e)
        cfg = {}
    print(f'  Config: version={cfg.get("_version", "?")}', file=sys.stderr)
    return {p: {**default, **cfg[p]} if isinstance(cfg.get(p), dict) else dict(default)
            for p in PATHOGENS}


def load_models(info: dict):
    """Load model + preprocessors for each pathogen. Returns (models, preps)."""
    models, preps = {}, {}
    for pathogen in info:
        name  = pathogen.replace(' ', '_')
        mpath = MODELS_DIR / f'{name}_model.pkl'
        if not mpath.exists():
            log.warning('%s: model not found (%s)', pathogen, mpath)
            continue
        try:
            pca_path = MODELS_DIR / f'{name}_pca.pkl'
            prep = {
                'selector':  joblib.load(MODELS_DIR / f'{name}_selector.pkl'),
                'pca':       joblib.load(pca_path) if pca_path.exists() else None,
                'scaler':    joblib.load(MODELS_DIR / f'{name}_scaler.pkl'),
                'kmer_dict': joblib.load(MODELS_DIR / f'{name}_kmer_dict.pkl'),
            }
            model = joblib.load(mpath)
        except Exception as e:
            log.error('%s: failed to load (%s)', pathogen, e)
            continue
        if not hasattr(model, 'predict_proba'):
            log.error('%s: model has no predict_proba — skipped', pathogen)
            continue
        k = kmer_size(prep['kmer_dict'])
        if info[pathogen]['k'] not in ('?', k):
            log.warning('%s: config says k=%s but the saved model uses k=%s — using k=%s '
                        '(config is stale, rerun src/train.py)', pathogen, info[pathogen]['k'], k, k)
        info[pathogen]['k'] = k
        models[pathogen], preps[pathogen] = model, prep
    return models, preps


# ── prediction ────────────────────────────────────────────────────────────────
def predict_all(seq: str, info: dict, models: dict, preps: dict) -> dict:
    """{pathogen: probability % (float) or None if unavailable/failed} for a validated sequence."""
    out = {}
    for pathogen in info:
        if pathogen not in models:
            out[pathogen] = None
            continue
        try:
            prep = preps[pathogen]
            X = prep['selector'].transform(seq_to_vector(seq, prep['kmer_dict']))
            if prep['pca'] is not None:
                X = prep['pca'].transform(X)
            X = prep['scaler'].transform(X)
            out[pathogen] = round(float(models[pathogen].predict_proba(X)[0][1]) * 100, 2)
        except Exception:
            log.exception('%s: prediction failed', pathogen)
            out[pathogen] = None
    return out
