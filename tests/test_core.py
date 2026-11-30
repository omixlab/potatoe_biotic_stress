"""Quick checks for the shared core, CLI parser and web API. Run: python -m pytest tests/  (or python tests/test_core.py)"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.core import seq_to_vector, validate
from predict_cli import read_fasta


def test_validate_rejects_multi_fasta():
    ok, msg = validate('>a\n' + 'A' * 30 + '\n>b\n' + 'C' * 30)
    assert not ok and 'Multiple' in msg


def test_validate_single_fasta_and_whitespace():
    assert validate('>a desc\nACGT ACGT\tACGT\nACGTACGTACGT\n') == (True, 'ACGTACGTACGTACGTACGTACGT')
    assert not validate('ACGT')[0]                 # too short
    assert not validate('ACGTX' * 10)[0]           # invalid char


def test_read_fasta_empty_headers():
    ids = [i for i, _ in read_fasta(io.StringIO('>\nACGT\n>\nGGGG\n>x y\nTT\n'))]
    assert ids == ['seq1', 'seq2', 'x']


def test_k_comes_from_kmer_dict():
    kd = {km: i for i, km in enumerate(['AA', 'AC', 'CA', 'CC'])}
    v = seq_to_vector('AACC', kd)                  # k=2: AA, AC, CC
    assert v.shape == (1, 4) and abs(v.sum() - 1) < 1e-6


def test_api_predict():
    from app import app
    c = app.test_client()
    assert c.post('/api/predict', json={'sequence': '>a\n' + 'A' * 30 + '\n>b\n' + 'C' * 30}).status_code == 400
    r = c.post('/api/predict', json={'sequence': 'ACGU' * 25})
    assert r.status_code == 200 and r.get_json()['top_prediction']['pathogen']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
