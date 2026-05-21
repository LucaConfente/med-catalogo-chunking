#!/usr/bin/env python3
"""
pipeline_hibrido_llm.py
=======================
Pipeline híbrido completo:

  1. Busca híbrida (TF-IDF + estruturada) → encontra candidatos
  2. Golden Prompt → Gemma 4 via Ollama confirma o produto
  3. Saída estruturada em JSON com orçamento completo

Fluxo:
  E-mail do cliente
       ↓
  Busca híbrida (top 3 candidatos por linha)
       ↓
  Golden Prompt enviado ao Gemma 4
       ↓
  JSON: { codigo, quantidade, confianca, justificativa }
       ↓
  Orçamento final com preços por UF/tipo de cliente
"""

import json
import re
import os
import math
from collections import defaultdict

try:
    import ollama
    OLLAMA_DISPONIVEL = True
except ImportError:
    OLLAMA_DISPONIVEL = False
    print("⚠️  ollama não instalado. Rode: pip install ollama")

# ══════════════════════════════════════════════════════════════════
# CONFIGURAÇÃO
# ══════════════════════════════════════════════════════════════════

MODELO_LLM  = "gemma4"   # nome exato conforme: ollama list
ALPHA       = 0.7        # peso busca estruturada vs TF-IDF
TOP_N       = 3          # candidatos enviados ao Gemma por linha
THRESHOLD   = 0.65       # score mínimo para confirmar sem chamar o Gemma

PASTA       = os.path.dirname(os.path.abspath(__file__))
RAIZ        = os.path.dirname(PASTA)              # sobe para /chunk
JSON_PATH   = os.path.join(RAIZ, "dados", "chunks_catalogo.json")
CORPUS_PATH = os.path.join(RAIZ, "dados", "corpus_texto.txt")
SAIDA_PATH  = os.path.join(RAIZ, "resultados", "orcamentos_hibrido_llm.json")

ICMS_CHAVE_POR_UF = {
    "SP": "ICMS_12", "MG": "ICMS_12", "RS": "ICMS_12",
    "PR": "ICMS_12", "SC": "ICMS_12", "DF": "ICMS_12",
    "RJ": "ICMS_20", "BA": "ICMS_20", "PE": "ICMS_20", "CE": "ICMS_20",
    "GO": "ICMS_17", "MT": "ICMS_17", "MS": "ICMS_17", "PA": "ICMS_17",
    "AC": "ICMS_17_ALC_AC_RR", "RR": "ICMS_17_ALC_AC_RR",
    "RO": "ICMS_17_5_ALC_RO",
    "AM": "ICMS_18_ALC_AM_AP", "AP": "ICMS_18_ALC_AM_AP",
}


# ══════════════════════════════════════════════════════════════════
# MÓDULO 1 — TF-IDF (mesmo do busca_hibrida.py)
# ══════════════════════════════════════════════════════════════════

STOPWORDS = {
    "DE", "DO", "DA", "E", "EM", "COM", "PARA", "POR", "UMA", "UM",
    "OS", "AS", "SE", "NO", "NA", "MG", "ML", "FR", "BL", "BLX",
    "FRX", "CAP", "XPE", "INJ", "GEL", "PO", "AMP", "CRE",
    "SOL", "GTS", "REF", "LIC", "B1", "B2", "C1", "C2",
}

def tokenizar(texto):
    tokens = re.split(r"[\s/+(),.;\[\]]+", texto.upper())
    return [t for t in tokens if t and t not in STOPWORDS and len(t) > 1]

def construir_tfidf(corpus_docs):
    N  = len(corpus_docs)
    df = defaultdict(int)
    tokenized = [tokenizar(doc) for doc in corpus_docs]
    for tokens in tokenized:
        for t in set(tokens):
            df[t] += 1
    idf = {t: math.log(N / df[t]) + 1 for t in df}
    tfidf_matrix = []
    for tokens in tokenized:
        tf    = defaultdict(float)
        for t in tokens:
            tf[t] += 1
        total = len(tokens) if tokens else 1
        vetor = {t: (freq / total) * idf.get(t, 0) for t, freq in tf.items()}
        tfidf_matrix.append(vetor)
    return tfidf_matrix, idf

def similaridade_cosseno(vec_a, vec_b):
    comuns = set(vec_a.keys()) & set(vec_b.keys())
    if not comuns:
        return 0.0
    dot    = sum(vec_a[t] * vec_b[t] for t in comuns)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

def buscar_tfidf(query, tfidf_matrix, idf, top_n=TOP_N):
    tokens_q = tokenizar(query)
    if not tokens_q:
        return []
    tf_q     = defaultdict(float)
    for t in tokens_q:
        tf_q[t] += 1
    total_q  = len(tokens_q)
    vec_q    = {t: (freq / total_q) * idf.get(t, 0) for t, freq in tf_q.items()}
    scores   = [(similaridade_cosseno(vec_q, vd), i) for i, vd in enumerate(tfidf_matrix)]
    scores.sort(key=lambda x: -x[0])
    return [(s, i) for s, i in scores[:top_n] if s > 0]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 2 — BUSCA ESTRUTURADA
# ══════════════════════════════════════════════════════════════════

FORMAS = {
    "COMPRIMIDO": "COM", "CAPSULA": "CAP",  "XAROPE":   "XPE",
    "INJETAVEL":  "INJ", "SOLUCAO": "SOL",  "GOTAS":    "GTS",
    "CREME":      "CRE", "AMPOLA":  "AMP",  "DRAGEA":   "DRG",
    "SUSPENSAO":  "SUS", "POMADA":  "POM",  "SPRAY":    "SPR",
    "COM": "COMPRIMIDO", "CAP": "CAPSULA",  "XPE": "XAROPE",
    "INJ": "INJETAVEL",  "SOL": "SOLUCAO",  "GTS": "GOTAS",
    "CRE": "CREME",      "AMP": "AMPOLA",   "DRG": "DRAGEA",
    "SUS": "SUSPENSAO",  "POM": "POMADA",   "SPR": "SPRAY",
}

def _tokens(texto):
    toks = set(re.split(r"[\s/+(),.;]+", texto.upper().strip()))
    toks = {t for t in toks if t}
    exp  = set(toks)
    for t in toks:
        if t in FORMAS:
            exp.add(FORMAS[t])
    return exp

def score_estruturado(chunk, query):
    q       = query.upper().strip()
    toks_q  = _tokens(query)
    if q == chunk["codigo_sap"]:                return 1.00
    if q == chunk["nome_produto"].upper():      return 0.95
    if q == chunk["principio_ativo"].upper():   return 0.90
    for s in chunk["sinonimos_nome"]:
        if q == s.upper():                      return 0.85
        if q in s.upper() or s.upper() in q:   return 0.65
    for s in chunk["sinonimos_principio"]:
        if q == s.upper():                      return 0.80
        if q in s.upper() or s.upper() in q:   return 0.60
    campos_id  = [chunk["nome_produto"]] + chunk["sinonimos_nome"]
    score_id   = 0.0
    for campo in campos_id:
        tc    = _tokens(campo)
        uniao = toks_q | tc
        s     = len(toks_q & tc) / max(len(uniao), 1)
        score_id = max(score_id, s)
    if score_id == 0:
        return 0.0
    toks_ap    = _tokens(chunk["apresentacao"])
    score_ap   = len(toks_q & toks_ap) / max(len(toks_ap), 1)
    return min((score_id * 10 + score_ap) / 11, 1.0)

def buscar_estruturado(query, chunks, top_n=TOP_N):
    scores = [(score_estruturado(c, query), i) for i, c in enumerate(chunks)]
    scores = [(s, i) for s, i in scores if s > 0]
    scores.sort(key=lambda x: -x[0])
    return scores[:top_n]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 3 — FUSÃO HÍBRIDA
# ══════════════════════════════════════════════════════════════════

def buscar_hibrido(query, chunks, tfidf_matrix, idf, top_n=TOP_N):
    res_est   = {i: s for s, i in buscar_estruturado(query, chunks, top_n * 2)}
    res_tfidf = {i: s for s, i in buscar_tfidf(query, tfidf_matrix, idf, top_n * 2)}
    indices   = set(res_est.keys()) | set(res_tfidf.keys())
    fusao = []
    for i in indices:
        s_est   = res_est.get(i, 0.0)
        s_tfidf = res_tfidf.get(i, 0.0)
        s_final = ALPHA * s_est + (1 - ALPHA) * s_tfidf
        fusao.append((s_final, chunks[i]["codigo_sap"], chunks[i], s_est, s_tfidf))
    fusao.sort(key=lambda x: (-x[0], x[1]))
    return fusao[:top_n]


# ══════════════════════════════════════════════════════════════════
# MÓDULO 4 — GOLDEN PROMPT
# ══════════════════════════════════════════════════════════════════

GOLDEN_PROMPT_TEMPLATE = """Você é um assistente especializado em farmácia e medicamentos.
Sua única função é identificar o produto correto em um pedido e extrair a quantidade.

## LINHA DO PEDIDO
"{linha}"

## CANDIDATOS ENCONTRADOS PELA BUSCA
{candidatos}

## REGRAS
1. Escolha o candidato que melhor corresponde à linha do pedido
2. Se nenhum candidato for adequado, use null para o código
3. A quantidade deve ser um número inteiro (padrão 1 se não informada)
4. A justificativa deve ser curta (máximo 15 palavras)
5. Responda APENAS com o JSON abaixo, sem explicações, sem markdown

## FORMATO DE RESPOSTA (JSON puro, sem ```):
{{
  "codigo": "XXXXXXX",
  "nome_produto": "NOME DO PRODUTO",
  "quantidade": 0,
  "confianca": "alta|media|baixa",
  "justificativa": "motivo da escolha em poucas palavras"
}}"""


def montar_candidatos_texto(candidatos):
    """Formata os candidatos para o prompt de forma legível pelo Gemma."""
    linhas = []
    for idx, (score, cod, chunk, s_est, s_tfidf) in enumerate(candidatos):
        linhas.append(
            f"Candidato {idx + 1}:\n"
            f"  Código SAP   : {chunk['codigo_sap']}\n"
            f"  Produto      : {chunk['nome_produto']}\n"
            f"  Apresentação : {chunk['apresentacao']}\n"
            f"  Princípio    : {chunk['principio_ativo']}\n"
            f"  Score híbrido: {score:.3f} "
            f"(estrut={s_est:.3f} / tfidf={s_tfidf:.3f})"
        )
    return "\n\n".join(linhas)


def chamar_gemma(prompt):
    """Envia o golden prompt ao Gemma 4 e retorna o JSON parseado."""
    if not OLLAMA_DISPONIVEL:
        return None

    try:
        resposta = ollama.chat(
            model=MODELO_LLM,
            messages=[{"role": "user", "content": prompt}]
        )
        texto = resposta.message.content.strip()

        # Remove blocos de código markdown se presentes
        texto = re.sub(r"```(?:json)?", "", texto).replace("```", "").strip()

        match = re.search(r"\{.*?\}", texto, re.DOTALL)
        if match:
            return json.loads(match.group())
    except Exception as e:
        print(f"    ⚠️  Erro Gemma: {e}")
    return None


# ══════════════════════════════════════════════════════════════════
# MÓDULO 5 — PREÇO E ORÇAMENTO
# ══════════════════════════════════════════════════════════════════

def detectar_tipo_cliente(msg):
    m = msg.upper()
    if any(p in m for p in ["REVENDA", "DISTRIBUIDORA"]): return "REVENDA"
    if any(p in m for p in ["FARMACIA", "LTDA", "S.A.", "CNPJ"]): return "PJ"
    return "PF"

def detectar_uf(msg):
    for uf in ICMS_CHAVE_POR_UF:
        if re.search(rf"\b{uf}\b", msg.upper()):
            return uf
    return None

def calcular_preco(chunk, tipo, uf):
    canal  = "PMC" if tipo == "PF" else "PF"
    tabela = chunk["precos"][canal]
    chave  = ICMS_CHAVE_POR_UF.get(uf, "ICMS_0") if uf else "ICMS_0"
    preco  = tabela.get(chave, 0.0)
    if preco == 0.0:
        candidatos = [v for v in tabela.values() if v > 0]
        preco = min(candidatos) if candidatos else 0.0
    return round(preco, 2)


# ══════════════════════════════════════════════════════════════════
# MÓDULO 6 — PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════════════════

def processar_email(email, chunks, tfidf_matrix, idf):
    print(f"\n{'='*58}")
    print("📧 E-mail:")
    print(email.strip())
    print("=" * 58)

    tipo = detectar_tipo_cliente(email)
    uf   = detectar_uf(email)
    print(f"👤 Cliente: {tipo} | UF: {uf or 'não informada'}\n")

    itens          = []
    prompts_usados = []

    for linha in email.strip().splitlines():
        linha = linha.strip()

        # Ignora linhas de informação do cliente (ex: "JoseFarmacia - Rio de Janeiro - RJ")
        if re.search(r"[A-Za-z].*-.*-.*[A-Z]{2}$", linha):
            continue
        # Ignora linhas com palavras-chave de identificação do cliente
        if any(p in linha.upper() for p in ["FARMACIA", "LTDA", "DISTRIBUIDORA", "CNPJ", "CPF"]):
            continue

        # Extrai termo de busca removendo quantidade
        termo = re.sub(r"^\d+[xX]\s*", "", linha)
        termo = re.sub(r"\s*[xX]\d+$", "", termo).strip()

        if not termo or len(termo) < 3:
            continue

        # Busca híbrida
        candidatos = buscar_hibrido(termo, chunks, tfidf_matrix, idf, top_n=TOP_N)
        if not candidatos:
            print(f"  ⚠️  Sem candidatos para: '{termo}'")
            continue

        melhor_score = candidatos[0][0]
        melhor_chunk = candidatos[0][2]

        # Score alto → confirma direto sem chamar LLM (economiza tempo)
        if melhor_score >= THRESHOLD:
            print(f"  ✓ Match direto (score {melhor_score:.3f}): {melhor_chunk['nome_produto']}")
            chunk_final  = melhor_chunk
            qty_match    = re.search(r"(\d+)[xX]|[xX](\d+)", linha)
            qty          = int(qty_match.group(1) or qty_match.group(2)) if qty_match else 1
            confianca    = "alta"
            justificativa = "match direto por score alto"
            prompt_usado = None

        else:
            # Score baixo → monta Golden Prompt e consulta Gemma 4
            print(f"  🤖 Score {melhor_score:.3f} — consultando {MODELO_LLM}...")
            candidatos_texto = montar_candidatos_texto(candidatos)
            prompt = GOLDEN_PROMPT_TEMPLATE.format(
                linha=linha,
                candidatos=candidatos_texto
            )
            prompt_usado = prompt

            resultado_llm = chamar_gemma(prompt)

            if resultado_llm and resultado_llm.get("codigo"):
                cod_llm     = resultado_llm["codigo"]
                chunk_final = next(
                    (c for _, _, c, _, _ in candidatos if c["codigo_sap"] == cod_llm),
                    melhor_chunk
                )
                qty          = resultado_llm.get("quantidade", 1)
                confianca    = resultado_llm.get("confianca", "media")
                justificativa = resultado_llm.get("justificativa", "")
                print(f"    → Gemma escolheu: {chunk_final['nome_produto']} "
                      f"(qty={qty}, confiança={confianca})")
            else:
                # Gemma não respondeu → usa melhor candidato do híbrido
                print(f"    → Gemma sem resposta, usando melhor candidato híbrido")
                chunk_final   = melhor_chunk
                qty_match     = re.search(r"(\d+)[xX]|[xX](\d+)", linha)
                qty           = int(qty_match.group(1) or qty_match.group(2)) if qty_match else 1
                confianca     = "baixa"
                justificativa = "fallback: melhor candidato híbrido"

        preco = calcular_preco(chunk_final, tipo, uf)
        itens.append({
            "produto":        chunk_final["nome_produto"],
            "apresentacao":   chunk_final["apresentacao"],
            "codigo_sap":     chunk_final["codigo_sap"],
            "principio_ativo": chunk_final["principio_ativo"],
            "quantidade":     qty,
            "preco_unitario": preco,
            "preco_total":    round(preco * qty, 2),
            "confianca":      confianca,
            "justificativa":  justificativa,
        })

        if prompt_usado:
            prompts_usados.append({
                "linha":  linha,
                "prompt": prompt_usado,
            })

    orcamento = {
        "cliente":        {"tipo": tipo, "uf": uf or "não informada"},
        "itens":          itens,
        "total":          round(sum(i["preco_total"] for i in itens), 2),
        "prompts_usados": prompts_usados,
    }

    print(f"\n📋 Total do orçamento: R$ {orcamento['total']:.2f}")
    return orcamento


# ══════════════════════════════════════════════════════════════════
# EXECUÇÃO — 3 mensagens do enunciado
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Carrega chunks
    if not os.path.exists(JSON_PATH):
        print(f"❌ {JSON_PATH} não encontrado. Rode catalogo.py primeiro.")
        exit(1)

    with open(JSON_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"✅ {len(chunks)} chunks carregados.")

    # Gera corpus e índice TF-IDF
    print("⏳ Construindo índice TF-IDF...")
    corpus_docs = []
    for c in chunks:
        corpus_docs.append(f"[{c['codigo_sap']}] {c['texto_busca']}")

    tfidf_matrix, idf = construir_tfidf(corpus_docs)
    print(f"✅ Índice pronto: {len(idf)} termos.\n")

    # 3 mensagens do enunciado
    msg1 = """10x ACICLOVIR 200MG COM BLX25
10x ALENIA 12/400MCG POINAL CAP FRX60+INAL
10x BIOMAG 15MG CAP BLX30 (B2)
JoseFarmacia - Rio de Janeiro - RJ"""

    msg2 = """10x 1000001
20x 1003649
30x 1006490
40x 1003648"""

    msg3 = """CLORIDRATO DE ISOTIPENDIL x10
RACECADOTRILA x20
SULFATO DE BLEOMICINA x30
PANAX GINSENG; ASSOCIAÇÕES x40"""

    resultados = {}
    for label, msg in [
        ("por_nome",            msg1),
        ("por_codigo",          msg2),
        ("por_principio_ativo", msg3),
    ]:
        resultados[label] = processar_email(msg, chunks, tfidf_matrix, idf)

    # Salva saída final
    os.makedirs(os.path.dirname(SAIDA_PATH), exist_ok=True)
    with open(SAIDA_PATH, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Orçamentos salvos em: {SAIDA_PATH}")
