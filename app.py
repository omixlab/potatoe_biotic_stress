#!/usr/bin/env python3
"""
BATATA — Biotic Attack Targeting Algorithm for Tuberosum Analysis
Aplicação web Flask para predição de lncRNAs responsivos a patógenos de batata.

Como rodar:
    python app.py                       # desenvolvimento
    gunicorn -w 2 -b 0.0.0.0:5000 app:app   # produção (modelos carregam no import)
Acesse: http://localhost:5000
"""

import os, random, time, warnings
from pathlib import Path
from collections import defaultdict
from functools import wraps

from flask import Flask, render_template, request, jsonify
from Bio import SeqIO

from src.core import ROOT, load_config, load_models, predict_all, validate

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ── Segurança ──────────────────────────────────────────────────────────────────
app.config['MAX_CONTENT_LENGTH'] = 512 * 1024   # 512 KB máximo por requisição

# Rate limiting simples em memória: max 10 predições por IP por minuto.
# shortcut: usa remote_addr e memória do processo; atrás de proxy reverso aplique
# werkzeug.middleware.proxy_fix.ProxyFix, e com vários workers use um store compartilhado.
_rate_store: dict = defaultdict(list)
RATE_LIMIT   = 10
RATE_WINDOW  = 60  # segundos
_RATE_MAX_IPS = 10_000

def rate_limit(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        ip  = request.remote_addr or 'unknown'
        now = time.time()
        if len(_rate_store) > _RATE_MAX_IPS:  # descarta IPs inativos para a memória não crescer sem limite
            for stale in [k for k, v in _rate_store.items() if not v or now - v[-1] >= RATE_WINDOW]:
                del _rate_store[stale]
        hits = [t for t in _rate_store[ip] if now - t < RATE_WINDOW]
        if len(hits) >= RATE_LIMIT:
            _rate_store[ip] = hits
            return jsonify({'error': 'Too many requests. Please try again shortly.'}), 429
        hits.append(now)
        _rate_store[ip] = hits
        return f(*args, **kwargs)
    return decorated

@app.after_request
def security_headers(response):
    response.headers['X-Content-Type-Options']  = 'nosniff'
    response.headers['X-Frame-Options']         = 'DENY'
    response.headers['Referrer-Policy']         = 'strict-origin-when-cross-origin'
    response.headers['Content-Security-Policy'] = (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self';"
    )
    return response

# ── Caminhos ──────────────────────────────────────────────────────────────────
# FASTA de lncRNAs: defina BATATA_DATA_PATH para usar o dataset completo.
# Se ausente, usa o FASTA de amostra embutido (data/sample_lncRNAs.fa) no botão "aleatório".
DATA_PATH    = Path(os.environ.get('BATATA_DATA_PATH', ROOT / 'data' / 'potato_data'))
LNCRNA_FASTA = DATA_PATH / 'Browse/Browse_sequence/lncRNA.fa'
SAMPLE_FASTA = ROOT / 'data' / 'sample_lncRNAs.fa'

# ── Informações estáticas por patógeno ────────────────────────────────────────
PATHOGEN_INFO = {
    'Alternaria solani':          {'tipo': 'Fungo',           'doenca': 'Pinta preta',            'icone': '🍄'},
    'Globodera spp':              {'tipo': 'Nematoide',       'doenca': 'Nematoide de cisto',     'icone': '🪱'},
    'Leptinotarsa decemlineata':  {'tipo': 'Inseto',          'doenca': 'Besouro da batata',      'icone': '🐛'},
    'Meloidogyne javanica':       {'tipo': 'Nematoide',       'doenca': 'Nematoide das galhas',   'icone': '🪱'},
    'Pectobacterium carotovorum': {'tipo': 'Bactéria',        'doenca': 'Podridão mole',          'icone': '🦠'},
    'Phytophthora infestans':     {'tipo': 'Oomiceto',        'doenca': 'Requeima',               'icone': '🍂'},
    'Potato virus A':             {'tipo': 'Vírus',           'doenca': 'Vírus A da batata',      'icone': '🧬'},
    'Potato virus Y':             {'tipo': 'Vírus',           'doenca': 'Vírus Y da batata',      'icone': '🧬'},
    'Ralstonia solanacearum':     {'tipo': 'Bactéria',        'doenca': 'Murcha bacteriana',      'icone': '🦠'},
    'Spongospora subterranea':    {'tipo': 'Protista',        'doenca': 'Sarna pulverulenta',     'icone': '🌿'},
    'Streptomyces scabies':       {'tipo': 'Actinobactéria',  'doenca': 'Sarna comum',            'icone': '🦠'},
    'Synchytrium endobioticum':   {'tipo': 'Fungo',           'doenca': 'Verruga da batata',      'icone': '🍄'},
}

# ── Sequências de exemplo ─────────────────────────────────────────────────────
def load_sequences() -> dict:
    if LNCRNA_FASTA.exists():
        fasta, origem = LNCRNA_FASTA, 'dataset completo'
    elif SAMPLE_FASTA.exists():
        fasta, origem = SAMPLE_FASTA, 'amostra embutida'
    else:
        print(f'  Aviso: nenhum FASTA encontrado ({LNCRNA_FASTA} nem {SAMPLE_FASTA})')
        print('  (defina BATATA_DATA_PATH=<pasta> para usar o dataset completo)')
        return {}
    seqs = {rec.id: str(rec.seq) for rec in SeqIO.parse(str(fasta), 'fasta')}
    print(f'  ✓ {len(seqs)} sequências carregadas ({origem})')
    return seqs

# Carrega no import para funcionar também com gunicorn / flask run, não só com `python app.py`.
print('Carregando modelos...')
MODELS_INFO           = load_config()
MODELS, PREPROCESSORS = load_models(MODELS_INFO)
SEQUENCES             = load_sequences()
print(f'  ✓ {len(MODELS)}/{len(MODELS_INFO)} modelos prontos')

# ── Rotas ─────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/info')
def info():
    out = {}
    for p, m in MODELS_INFO.items():
        out[p] = {**m, **PATHOGEN_INFO.get(p, {}), 'loaded': p in MODELS}
    return jsonify({'total_pathogens': len(MODELS_INFO), 'models_loaded': len(MODELS), 'pathogens': out})

@app.route('/api/random')
def random_seq():
    if not SEQUENCES:
        return jsonify({'error': 'Sequence database not loaded.'}), 500
    sid = random.choice(list(SEQUENCES))
    return jsonify({'id': sid, 'sequence': SEQUENCES[sid], 'length': len(SEQUENCES[sid])})

@app.route('/api/predict', methods=['POST'])
@rate_limit
def predict():
    try:
        body = request.get_json(silent=True) or {}
        ok, result = validate(body.get('sequence', ''))
        if not ok:
            return jsonify({'error': result}), 400
        seq = result

        if not MODELS:
            return jsonify({'error': 'No models loaded.'}), 503

        probs = predict_all(seq, MODELS_INFO, MODELS, PREPROCESSORS)
        predictions = {
            p: {'probabilidade': v,
                'f1_modelo': MODELS_INFO[p]['f1'],
                'status': 'ok' if v is not None else ('indisponivel' if p not in MODELS else 'erro')}
            for p, v in probs.items()
        }

        valid = {p: v for p, v in predictions.items() if v['status'] == 'ok'}
        if not valid:
            return jsonify({'error': 'No prediction available.', 'predictions': predictions}), 200

        # Modelos binários independentes: o "top" é só o maior escore, não uma classificação entre patógenos.
        top = max(valid, key=lambda p: valid[p]['probabilidade'])
        return jsonify({
            'sequence_length': len(seq),
            'predictions': predictions,
            'top_prediction': {
                'pathogen': top,
                **valid[top],
                **PATHOGEN_INFO.get(top, {}),
            },
            'pathogen_info': PATHOGEN_INFO,
        })
    except Exception:
        app.logger.exception('predict failed')
        return jsonify({'error': 'Internal server error.'}), 500

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('Acesse: http://localhost:5000\n')
    debug = os.environ.get('BATATA_DEBUG', '0') == '1'
    app.run(debug=debug, port=5000)
