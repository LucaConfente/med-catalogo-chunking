#!/usr/bin/env python3
"""
busca_hibrida.py
================
Abordagem híbrida de busca para o catálogo de medicamentos.

Combina duas estratégias complementares:

  1. BUSCA ESTRUTURADA (JSON)
     Compara o termo de busca contra campos indexados do chunk:
     código SAP, nome, princípio ativo, sinônimos.
     Rápida e precisa para queries exatas ou semi-exatas.

  2. BUSCA TEXTUAL (TF-IDF)
     Representa cada chunk como documento de texto (texto_busca)
     e aplica TF-IDF + similaridade de cosseno para encontrar
     o chunk semanticamente mais próximo da query.
     Funciona bem para linguagem informal e variações de escrita.

  FUSÃO HÍBRIDA
     Score final = α × score_estruturado + (1-α) × score_tfidf
     α = 0.7 por padrão (estruturado tem mais peso, mas TF-IDF
     desempata e captura casos informais).

Geração de corpus de texto:
  Além dos JSONs já existentes, este script gera:
    - corpus_texto.txt  : um documento por linha para debug/análise
    - busca_hibrida_resultado.json : relatório completo dos testes
"""

import json
import re
import os
import math
from collections import defaultdict

# ══════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ══════════════════════════════════════════════════════════════════

ALPHA = 0.7          # peso da busca estruturada (0-1)
TOP_N = 5            # candidatos retornados por busca

PASTA        = os.path.dirname(os.path.abspath(__file__))  # pasta scripts/
RAIZ         = os.path.dirname(PASTA)                       # pasta chunk/

JSON_PATH    = os.path.join(RAIZ, "dados",      "chunks_catalogo.json")
CORPUS_PATH  = os.path.join(RAIZ, "dados",      "corpus_texto.txt")
RESULT_PATH  = os.path.join(RAIZ, "resultados", "busca_hibrida_resultado.json")
# ══════════════════════════════════════════════════════════════════
# MÓDULO 1 — CORPUS DE TEXTO
# Gera o arquivo de texto a partir dos chunks JSON
# ══════════════════════════════════════════════════════════════════

def gerar_corpus_texto(chunks, caminho):
    """
    Gera corpus_texto.txt — um documento por linha.
    Cada linha é o texto_busca enriquecido do chunk,
    precedido pelo código SAP para identificação.

    Formato:
      [codigo_sap] Produto: X. Princípio ativo: Y. ...
    """
    linhas = []
    for c in chunks:
        linha = f"[{c['codigo_sap']}] {c['texto_busca']}"
        linhas.append(linha)

    with open(caminho, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))

    print(f"📄 Corpus de texto gerado: {len(linhas)} documentos → {caminho}")
    return linhas


# ══════════════════════════════════════════════════════════════════
# MÓDULO 2 — TF-IDF
# Implementação manual (sem sklearn) para manter dependências mínimas
# ══════════════════════════════════════════════════════════════════

# Stopwords farmacêuticas — tokens que não agregam na busca
STOPWORDS = {
    "DE", "DO", "DA", "E", "EM", "COM", "PARA", "POR", "UMA", "UM",
    "OS", "AS", "SE", "NO", "NA", "MG", "ML", "FR", "BL", "BLX",
    "FRX", "CAP", "COM", "XPE", "INJ", "GEL", "PO", "AMP", "CRE",
    "SOL", "GTS", "REF", "LIC", "B1", "B2", "C1", "C2",
}


def tokenizar(texto):
    """Tokeniza e normaliza o texto, removendo stopwords."""
    tokens = re.split(r"[\s/+(),.;\[\]]+", texto.upper())
    return [t for t in tokens if t and t not in STOPWORDS and len(t) > 1]


def construir_tfidf(corpus_docs):
    """
    Constrói índice TF-IDF a partir dos documentos do corpus.

    Retorna:
      - tfidf_matrix : lista de dicts {termo: score} por documento
      - idf          : dict {termo: idf_score}
    """
    N = len(corpus_docs)
    df = defaultdict(int)   # document frequency

    # Tokeniza todos os documentos
    tokenized = [tokenizar(doc) for doc in corpus_docs]

    # Calcula document frequency
    for tokens in tokenized:
        for t in set(tokens):
            df[t] += 1

    # Calcula IDF: log(N / df) + 1 (suavizado)
    idf = {t: math.log(N / df[t]) + 1 for t in df}

    # Calcula TF-IDF por documento
    tfidf_matrix = []
    for tokens in tokenized:
        tf = defaultdict(float)
        for t in tokens:
            tf[t] += 1
        # Normaliza TF pelo total de tokens
        total = len(tokens) if tokens else 1
        vetor = {t: (freq / total) * idf.get(t, 0) for t, freq in tf.items()}
        tfidf_matrix.append(vetor)

    return tfidf_matrix, idf


def similaridade_cosseno(vec_a, vec_b):
    """Calcula similaridade de cosseno entre dois vetores TF-IDF."""
    termos_comuns = set(vec_a.keys()) & set(vec_b.keys())
    if not termos_comuns:
        return 0.0

    dot = sum(vec_a[t] * vec_b[t] for t in termos_comuns)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def buscar_tfidf(query, tfidf_matrix, idf, top_n=TOP_N):
    """
    Busca os documentos mais similares à query usando TF-IDF + cosseno.
    Retorna lista de (score, índice_do_chunk).
    """
    tokens_q = tokenizar(query)
    if not tokens_q:
        return []

    # Monta vetor da query
    tf_q = defaultdict(float)
    for t in tokens_q:
        tf_q[t] += 1
    total_q = len(tokens_q)
    vec_query = {t: (freq / total_q) * idf.get(t, 0) for t, freq in tf_q.items()}

    # Calcula similaridade contra todos os documentos
    scores = [
        (similaridade_cosseno(vec_query, vec_doc), idx)
        for idx, vec_doc in enumerate(tfidf_matrix)
    ]
    scores.sort(key=lambda x: -x[0])
    return [(s, i) for s, i in scores[:top_n] if s > 0]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 3 — BUSCA ESTRUTURADA (JSON)
# Mesmo motor do pipelineLLM.py, normalizado para score 0-1
# ══════════════════════════════════════════════════════════════════

FORMAS_SINONIMOS = {
    "COMPRIMIDO": "COM", "CAPSULA": "CAP",  "XAROPE":    "XPE",
    "INJETAVEL":  "INJ", "SOLUCAO": "SOL",  "GOTAS":     "GTS",
    "CREME":      "CRE", "AMPOLA":  "AMP",  "DRAGEA":    "DRG",
    "SUSPENSAO":  "SUS", "POMADA":  "POM",  "SPRAY":     "SPR",
    "COM": "COMPRIMIDO", "CAP": "CAPSULA",  "XPE": "XAROPE",
    "INJ": "INJETAVEL",  "SOL": "SOLUCAO",  "GTS": "GOTAS",
    "CRE": "CREME",      "AMP": "AMPOLA",   "DRG": "DRAGEA",
    "SUS": "SUSPENSAO",  "POM": "POMADA",   "SPR": "SPRAY",
}


def _tokens(texto):
    tokens = set(re.split(r"[\s/+(),.;]+", texto.upper().strip()))
    tokens = {t for t in tokens if t}
    expandidos = set(tokens)
    for t in tokens:
        if t in FORMAS_SINONIMOS:
            expandidos.add(FORMAS_SINONIMOS[t])
    return expandidos


def score_estruturado(chunk, query):
    """
    Retorna score 0-1 baseado em match estruturado.
    Hierarquia de confiança:
      código exato    → 1.00
      nome exato      → 0.95
      princípio exato → 0.90
      sinônimos       → 0.60-0.85
      Jaccard tokens  → proporcional
    """
    q = query.upper().strip()
    tokens_q = _tokens(query)

    # Match exato por código
    if q == chunk["codigo_sap"]:
        return 1.00

    # Match exato por nome
    if q == chunk["nome_produto"].upper():
        return 0.95

    # Match exato por princípio ativo
    if q == chunk["principio_ativo"].upper():
        return 0.90

    # Match em sinônimos de nome
    for s in chunk["sinonimos_nome"]:
        if q == s.upper():
            return 0.85
        if q in s.upper() or s.upper() in q:
            return 0.65

    # Match em sinônimos de princípio
    for s in chunk["sinonimos_principio"]:
        if q == s.upper():
            return 0.80
        if q in s.upper() or s.upper() in q:
            return 0.60

    # Score por Jaccard (identidade + apresentação)
    campos_id = [chunk["nome_produto"]] + chunk["sinonimos_nome"]
    score_id = 0.0
    for campo in campos_id:
        tc = _tokens(campo)
        uniao = tokens_q | tc
        s = len(tokens_q & tc) / max(len(uniao), 1)
        score_id = max(score_id, s)

    if score_id == 0:
        return 0.0

    tokens_apres = _tokens(chunk["apresentacao"])
    score_apres = len(tokens_q & tokens_apres) / max(len(tokens_apres), 1)

    # Combina: identidade peso 10x, apresentação peso 1x → normaliza para 0-1
    score_raw = score_id * 10 + score_apres
    return min(score_raw / 11, 1.0)


def buscar_estruturado(query, chunks, top_n=TOP_N):
    """Retorna lista de (score_0_1, índice_do_chunk)."""
    scores = [(score_estruturado(c, query), i) for i, c in enumerate(chunks)]
    scores = [(s, i) for s, i in scores if s > 0]
    scores.sort(key=lambda x: -x[0])
    return scores[:top_n]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 4 — FUSÃO HÍBRIDA
# ══════════════════════════════════════════════════════════════════

def buscar_hibrido(query, chunks, tfidf_matrix, idf, alpha=ALPHA, top_n=TOP_N):
    """
    Fusão dos dois motores de busca.

    Score final = α × score_estruturado + (1-α) × score_tfidf

    Retorna lista de dicts com os melhores candidatos e seus scores.
    """
    # Resultados de cada motor
    res_estrut = {i: s for s, i in buscar_estruturado(query, chunks, top_n=top_n * 2)}
    res_tfidf  = {i: s for s, i in buscar_tfidf(query, tfidf_matrix, idf, top_n=top_n * 2)}

    # União dos índices candidatos
    indices = set(res_estrut.keys()) | set(res_tfidf.keys())

    fusao = []
    for i in indices:
        s_est   = res_estrut.get(i, 0.0)
        s_tfidf = res_tfidf.get(i, 0.0)
        s_final = alpha * s_est + (1 - alpha) * s_tfidf
        fusao.append({
            "indice":            i,
            "chunk":             chunks[i],
            "score_estruturado": round(s_est, 4),
            "score_tfidf":       round(s_tfidf, 4),
            "score_hibrido":     round(s_final, 4),
        })

    fusao.sort(key=lambda x: (-x["score_hibrido"], x["chunk"]["codigo_sap"]))
    return fusao[:top_n]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 5 — BATERIA DE TESTES HÍBRIDA
# ══════════════════════════════════════════════════════════════════

# Para produtos com múltiplos SKUs, qualquer SKU do produto correto é aceito
GABARITO = {
    "nome_aciclovir":       {"1005119", "1006459", "1001751", "1006449"},
    "nome_alenia":          {"1005502", "1006328", "1002219", "1006410", "1006409",
                             "1002220", "1006368", "1006373", "1000310", "1006376",
                             "1006413", "1000309", "1006375", "1006412"},
    "nome_biomag":          {"1002588", "1005439", "1002589", "1005440"},
    "nome_accuvit":         {"1000001"},
    "nome_andantol":        {"1000519"},
    "nome_avide":           {"1004612", "1006611"},
    "nome_bonar":           {"1006829"},
    "nome_geriaton":        {"1000180"},
    "cod_1000001":          {"1000001"},
    "cod_1003649":          {"1003649"},
    "cod_1006490":          {"1006490"},
    "cod_1003648":          {"1003648"},
    "cod_1000519":          {"1000519"},
    "princ_isotipendil":    {"1000519"},
    "princ_racecadotrila":  {"1004612", "1006611"},
    "princ_bleomicina":     {"1006829"},
    "princ_ginseng":        {"1000180"},
    "princ_acebrofilina":   {"1003649", "1006490", "1003648", "1006496", "1000211"},
    "princ_aciclovir":      {"1005119", "1006459", "1001751", "1006449"},
    "princ_budesonida":     {"1005502", "1006328", "1002219", "1006410", "1006409", "1000610",
                             "1002220", "1006368", "1006373"},
}

CASOS = [
    # Exatos
    ("nome_aciclovir",      "ACICLOVIR 200MG COM BLX25",                  "nome"),
    ("nome_alenia",         "ALENIA 12/400MCG POINAL CAP FRX60+INAL",     "nome"),
    ("nome_biomag",         "BIOMAG 15MG CAP BLX30 (B2)",                 "nome"),
    ("nome_accuvit",        "ACCUVIT COMREV FRX30",                       "nome"),
    ("nome_andantol",       "ANDANTOL",                                   "nome"),
    ("nome_avide",          "AVIDE",                                      "nome"),
    ("nome_bonar",          "BONAR",                                      "nome"),
    ("nome_geriaton",       "GERIATON",                                   "nome"),
    # Parciais
    ("nome_aciclovir",      "ACICLOVIR 200MG",                            "nome_parcial"),
    ("nome_biomag",         "BIOMAG 15MG",                                "nome_parcial"),
    # Informais
    ("nome_aciclovir",      "aciclovir comprimido 200mg",                 "nome_informal"),
    ("nome_accuvit",        "accuvit comprimido",                         "nome_informal"),
    ("nome_andantol",       "andantol gel",                               "nome_informal"),
    ("nome_biomag",         "biomag capsula",                             "nome_informal"),
    # Códigos
    ("cod_1000001",         "1000001",                                    "codigo"),
    ("cod_1003649",         "1003649",                                    "codigo"),
    ("cod_1006490",         "1006490",                                    "codigo"),
    ("cod_1003648",         "1003648",                                    "codigo"),
    ("cod_1000519",         "1000519",                                    "codigo"),
    # Princípio ativo exato
    ("princ_isotipendil",   "CLORIDRATO DE ISOTIPENDIL",                  "principio"),
    ("princ_racecadotrila", "RACECADOTRILA",                              "principio"),
    ("princ_bleomicina",    "SULFATO DE BLEOMICINA",                      "principio"),
    ("princ_ginseng",       "PANAX GINSENG; ASSOCIAÇÕES",                 "principio"),
    ("princ_acebrofilina",  "ACEBROFILINA",                               "principio"),
    ("princ_aciclovir",     "ACICLOVIR",                                  "principio"),
    ("princ_budesonida",    "BUDESONIDA",                                 "principio"),
    # Sem prefixo químico
    ("princ_isotipendil",   "ISOTIPENDIL",                                "principio_sem_prefixo"),
    ("princ_bleomicina",    "BLEOMICINA",                                 "principio_sem_prefixo"),
    # Informal
    ("princ_racecadotrila", "racecadotrila",                              "principio_informal"),
    ("princ_ginseng",       "ginseng",                                    "principio_informal"),
]


def rodar_testes_hibridos(chunks, tfidf_matrix, idf):
    resultados = []
    acertos_hibrido    = 0
    acertos_estruturado = 0
    acertos_tfidf      = 0

    for gab_id, query, tipo in CASOS:
        esperado = GABARITO[gab_id]

        # Busca híbrida
        res_hibrido = buscar_hibrido(query, chunks, tfidf_matrix, idf, top_n=1)
        chunk_h = res_hibrido[0]["chunk"] if res_hibrido else None
        acerto_h = chunk_h and chunk_h["codigo_sap"] in esperado

        # Busca só estruturada
        res_est = buscar_estruturado(query, chunks, top_n=1)
        chunk_e = chunks[res_est[0][1]] if res_est else None
        acerto_e = chunk_e and chunk_e["codigo_sap"] in esperado

        # Busca só TF-IDF
        res_tf = buscar_tfidf(query, tfidf_matrix, idf, top_n=1)
        chunk_t = chunks[res_tf[0][1]] if res_tf else None
        acerto_t = chunk_t and chunk_t["codigo_sap"] in esperado

        if acerto_h: acertos_hibrido += 1
        if acerto_e: acertos_estruturado += 1
        if acerto_t: acertos_tfidf += 1

        resultados.append({
            "caso":              f"{tipo}_{query[:30]}",
            "tipo":              tipo,
            "query":             query,
            "esperado":          esperado,
            # Híbrido
            "hibrido_codigo":    chunk_h["codigo_sap"] if chunk_h else "NÃO ENCONTRADO",
            "hibrido_produto":   chunk_h["nome_produto"] if chunk_h else "NÃO ENCONTRADO",
            "hibrido_acerto":    acerto_h,
            "hibrido_score":     res_hibrido[0]["score_hibrido"] if res_hibrido else 0,
            # Só estruturado
            "estrut_codigo":     chunk_e["codigo_sap"] if chunk_e else "NÃO ENCONTRADO",
            "estrut_acerto":     acerto_e,
            "estrut_score":      round(res_est[0][0], 4) if res_est else 0,
            # Só TF-IDF
            "tfidf_codigo":      chunk_t["codigo_sap"] if chunk_t else "NÃO ENCONTRADO",
            "tfidf_acerto":      acerto_t,
            "tfidf_score":       round(res_tf[0][0], 4) if res_tf else 0,
        })

    total = len(CASOS)
    relatorio = {
        "configuracao": {
            "alpha_estruturado": ALPHA,
            "alpha_tfidf":       round(1 - ALPHA, 2),
            "total_chunks":      len(chunks),
            "total_testes":      total,
        },
        "acuracia": {
            "hibrido_%":        round(acertos_hibrido    / total * 100, 1),
            "so_estruturado_%": round(acertos_estruturado / total * 100, 1),
            "so_tfidf_%":       round(acertos_tfidf      / total * 100, 1),
            "acertos_hibrido":         acertos_hibrido,
            "acertos_so_estruturado":  acertos_estruturado,
            "acertos_so_tfidf":        acertos_tfidf,
        },
        "analise_ganhos": {
            "hibrido_ganhou_sobre_estruturado": sum(
                1 for r in resultados if r["hibrido_acerto"] and not r["estrut_acerto"]
            ),
            "hibrido_ganhou_sobre_tfidf": sum(
                1 for r in resultados if r["hibrido_acerto"] and not r["tfidf_acerto"]
            ),
            "tfidf_contribuiu_para_hibrido": sum(
                1 for r in resultados
                if r["hibrido_acerto"] and not r["estrut_acerto"] and r["tfidf_acerto"]
            ),
        },
        "detalhes": resultados,
    }

    return relatorio


# ══════════════════════════════════════════════════════════════════
# EXECUÇÃO
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 1. Carrega chunks
    if not os.path.exists(JSON_PATH):
        print("❌ chunks_catalogo.json não encontrado. Rode o catalogo.py primeiro.")
        exit(1)

    with open(JSON_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"✅ {len(chunks)} chunks carregados.")

    # 2. Gera corpus de texto
    corpus_docs = gerar_corpus_texto(chunks, CORPUS_PATH)

    # 3. Constrói índice TF-IDF
    print("⏳ Construindo índice TF-IDF...")
    tfidf_matrix, idf = construir_tfidf(corpus_docs)
    print(f"✅ Índice construído: {len(idf)} termos únicos.\n")

    # 4. Roda bateria de testes
    print(f"🧪 Rodando {len(CASOS)} testes híbridos...\n")
    relatorio = rodar_testes_hibridos(chunks, tfidf_matrix, idf)

    # 5. Salva resultado
    # Converte sets para listas (JSON não serializa sets)
    def convert_sets(obj):
        if isinstance(obj, set): return list(obj)
        if isinstance(obj, dict): return {k: convert_sets(v) for k, v in obj.items()}
        if isinstance(obj, list): return [convert_sets(x) for x in obj]
        return obj

    with open(RESULT_PATH, "w", encoding="utf-8") as f:
        json.dump(convert_sets(relatorio), f, ensure_ascii=False, indent=2)

    # 6. Imprime resumo
    ac = relatorio["acuracia"]
    cfg = relatorio["configuracao"]
    ga  = relatorio["analise_ganhos"]

    print("=" * 55)
    print("  RESULTADO — BUSCA HÍBRIDA")
    print("=" * 55)
    print(f"  α estruturado = {cfg['alpha_estruturado']} | α TF-IDF = {cfg['alpha_tfidf']}")
    print(f"  Total testes  = {cfg['total_testes']}")
    print()
    print(f"  {'Sistema':<22} {'Acurácia':>10}  {'Acertos':>8}")
    print(f"  {'-'*42}")
    print(f"  {'Híbrido (estrut + TF-IDF)':<22} {ac['hibrido_%']:>9.1f}%  {ac['acertos_hibrido']:>5}/{cfg['total_testes']}")
    print(f"  {'Só estruturado':<22} {ac['so_estruturado_%']:>9.1f}%  {ac['acertos_so_estruturado']:>5}/{cfg['total_testes']}")
    print(f"  {'Só TF-IDF':<22} {ac['so_tfidf_%']:>9.1f}%  {ac['acertos_so_tfidf']:>5}/{cfg['total_testes']}")
    print()
    print(f"  Híbrido ganhou sobre só estruturado : {ga['hibrido_ganhou_sobre_estruturado']} casos")
    print(f"  TF-IDF contribuiu para o híbrido    : {ga['tfidf_contribuiu_para_hibrido']} casos")
    print("=" * 55)
    print(f"\n✅ Relatório salvo em: {RESULT_PATH}")
    print(f"📄 Corpus de texto  : {CORPUS_PATH}")

    # 7. Lista erros
    erros = [r for r in relatorio["detalhes"] if not r["hibrido_acerto"]]
    if erros:
        print(f"\n⚠️  {len(erros)} erro(s) do híbrido:")
        for e in erros:
            print(f"   [{e['tipo']}] '{e['query']}'")
            print(f"     esperado : {e['esperado']}")
            print(f"     retornou : {e['hibrido_codigo']} "
                  f"(est={e['estrut_score']:.3f} tfidf={e['tfidf_score']:.3f})")
