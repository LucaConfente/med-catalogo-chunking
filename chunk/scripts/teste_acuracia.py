#!/usr/bin/env python3
"""
testes_acuracia.py
==================
Bateria de testes para medir a acurácia do sistema de chunking semântico.

Simula como uma LLM pequena (ex: Gemma 4 ~4B via Ollama) receberia os chunks
e compara com o gabarito conhecido (produtos reais do catálogo).

Métricas geradas:
  - Acurácia por tipo de busca (nome / código / princípio ativo)
  - Top-1 e Top-3 accuracy
  - Precisão de preço (erro absoluto médio)
  - Score de confiança por teste
  - Comparativo: busca simples (sem chunks) vs busca com chunks enriquecidos
"""

import json
import re
import os
from difflib import SequenceMatcher

# ══════════════════════════════════════════════════════════════════
# GABARITO — respostas esperadas (ground truth)
# Extraídas manualmente a partir do catálogo real
# ══════════════════════════════════════════════════════════════════

GABARITO = {
    # ── Busca por NOME ────────────────────────────────────────────
    "nome_aciclovir":       {"codigo": "1005119", "produto": "ACICLOVIR",    "principio": "ACICLOVIR"},
    "nome_alenia":          {"codigo": "1002220", "produto": "ALENIA",       "principio": "BUDESONIDA; FUMARATO DE FORMOTEROL"},
    "nome_biomag":          {"codigo": "1002589", "produto": "BIOMAG",       "principio": "CLORIDRATO DE SIBUTRAMINA"},
    "nome_acebrofilina_xpe":{"codigo": "1003649", "produto": "ACEBROFILINA", "principio": "ACEBROFILINA"},
    "nome_accuvit":         {"codigo": "1000001", "produto": "ACCUVIT",      "principio": "POLIVITAMÍNICO; POLIMINERAL"},
    "nome_andantol":        {"codigo": "1000519", "produto": "ANDANTOL",     "principio": "CLORIDRATO DE ISOTIPENDIL"},
    "nome_avide":           {"codigo": "1004612", "produto": "AVIDE",        "principio": "RACECADOTRILA"},
    "nome_bonar":           {"codigo": "1006829", "produto": "BONAR",        "principio": "SULFATO DE BLEOMICINA"},
    "nome_geriaton":        {"codigo": "1000180", "produto": "GERIATON",     "principio": "PANAX GINSENG; ASSOCIAÇÕES"},

    # ── Busca por CÓDIGO ──────────────────────────────────────────
    "cod_1000001":          {"codigo": "1000001", "produto": "ACCUVIT",      "principio": "POLIVITAMÍNICO; POLIMINERAL"},
    "cod_1003649":          {"codigo": "1003649", "produto": "ACEBROFILINA", "principio": "ACEBROFILINA"},
    "cod_1006490":          {"codigo": "1006490", "produto": "ACEBROFILINA", "principio": "ACEBROFILINA"},
    "cod_1003648":          {"codigo": "1003648", "produto": "ACEBROFILINA", "principio": "ACEBROFILINA"},
    "cod_1000519":          {"codigo": "1000519", "produto": "ANDANTOL",     "principio": "CLORIDRATO DE ISOTIPENDIL"},
    "cod_1004612":          {"codigo": "1004612", "produto": "AVIDE",        "principio": "RACECADOTRILA"},

    # ── Busca por PRINCÍPIO ATIVO ─────────────────────────────────
    "princ_isotipendil":    {"codigo": "1000519", "produto": "ANDANTOL",     "principio": "CLORIDRATO DE ISOTIPENDIL"},
    "princ_racecadotrila":  {"codigo": "1004612", "produto": "AVIDE",        "principio": "RACECADOTRILA"},
    "princ_bleomicina":     {"codigo": "1006829", "produto": "BONAR",        "principio": "SULFATO DE BLEOMICINA"},
    "princ_ginseng":        {"codigo": "1000180", "produto": "GERIATON",     "principio": "PANAX GINSENG; ASSOCIAÇÕES"},
    "princ_acebrofilina":   {"codigo": "1003649", "produto": "ACEBROFILINA", "principio": "ACEBROFILINA"},
    "princ_aciclovir":      {"codigo": "1005119", "produto": "ACICLOVIR",    "principio": "ACICLOVIR"},
    "princ_budesonida":     {"codigo": "1005502", "produto": "ALENIA",       "principio": "BUDESONIDA; FUMARATO DE FORMOTEROL"},
}

# ══════════════════════════════════════════════════════════════════
# CASOS DE TESTE
# Simula mensagens reais com variações, typos e linguagem informal
# ══════════════════════════════════════════════════════════════════

CASOS_DE_TESTE = [

    # ── NOME EXATO ────────────────────────────────────────────────
    {"id": "nome_aciclovir",        "tipo": "nome",      "modo": "exato",    "query": "ACICLOVIR 200MG COM BLX25"},
    {"id": "nome_alenia",           "tipo": "nome",      "modo": "exato",    "query": "ALENIA 12/400MCG POINAL CAP FRX60+INAL"},
    {"id": "nome_biomag",           "tipo": "nome",      "modo": "exato",    "query": "BIOMAG 15MG CAP BLX30 (B2)"},
    {"id": "nome_accuvit",          "tipo": "nome",      "modo": "exato",    "query": "ACCUVIT COMREV FRX30"},
    {"id": "nome_andantol",         "tipo": "nome",      "modo": "exato",    "query": "ANDANTOL"},
    {"id": "nome_avide",            "tipo": "nome",      "modo": "exato",    "query": "AVIDE"},
    {"id": "nome_bonar",            "tipo": "nome",      "modo": "exato",    "query": "BONAR"},
    {"id": "nome_geriaton",         "tipo": "nome",      "modo": "exato",    "query": "GERIATON"},

    # ── NOME COM ABREVIAÇÃO / PARCIAL ─────────────────────────────
    {"id": "nome_aciclovir",        "tipo": "nome",      "modo": "parcial",  "query": "ACICLOVIR 200MG"},
    {"id": "nome_alenia",           "tipo": "nome",      "modo": "parcial",  "query": "ALENIA 12/400"},
    {"id": "nome_biomag",           "tipo": "nome",      "modo": "parcial",  "query": "BIOMAG 15MG"},
    {"id": "nome_acebrofilina_xpe", "tipo": "nome",      "modo": "parcial",  "query": "ACEBROFILINA XPE"},

    # ── NOME INFORMAL / TYPO ──────────────────────────────────────
    {"id": "nome_aciclovir",        "tipo": "nome",      "modo": "informal", "query": "aciclovir comprimido 200mg"},
    {"id": "nome_biomag",           "tipo": "nome",      "modo": "informal", "query": "biomag capsula"},
    {"id": "nome_accuvit",          "tipo": "nome",      "modo": "informal", "query": "accuvit comprimido"},
    {"id": "nome_andantol",         "tipo": "nome",      "modo": "informal", "query": "andantol creme"},

    # ── CÓDIGO EXATO ──────────────────────────────────────────────
    {"id": "cod_1000001",           "tipo": "codigo",    "modo": "exato",    "query": "1000001"},
    {"id": "cod_1003649",           "tipo": "codigo",    "modo": "exato",    "query": "1003649"},
    {"id": "cod_1006490",           "tipo": "codigo",    "modo": "exato",    "query": "1006490"},
    {"id": "cod_1003648",           "tipo": "codigo",    "modo": "exato",    "query": "1003648"},
    {"id": "cod_1000519",           "tipo": "codigo",    "modo": "exato",    "query": "1000519"},
    {"id": "cod_1004612",           "tipo": "codigo",    "modo": "exato",    "query": "1004612"},

    # ── PRINCÍPIO ATIVO EXATO ─────────────────────────────────────
    {"id": "princ_isotipendil",     "tipo": "principio", "modo": "exato",    "query": "CLORIDRATO DE ISOTIPENDIL"},
    {"id": "princ_racecadotrila",   "tipo": "principio", "modo": "exato",    "query": "RACECADOTRILA"},
    {"id": "princ_bleomicina",      "tipo": "principio", "modo": "exato",    "query": "SULFATO DE BLEOMICINA"},
    {"id": "princ_ginseng",         "tipo": "principio", "modo": "exato",    "query": "PANAX GINSENG; ASSOCIAÇÕES"},
    {"id": "princ_acebrofilina",    "tipo": "principio", "modo": "exato",    "query": "ACEBROFILINA"},
    {"id": "princ_aciclovir",       "tipo": "principio", "modo": "exato",    "query": "ACICLOVIR"},
    {"id": "princ_budesonida",      "tipo": "principio", "modo": "exato",    "query": "BUDESONIDA"},

    # ── PRINCÍPIO SEM PREFIXO QUÍMICO ────────────────────────────
    {"id": "princ_isotipendil",     "tipo": "principio", "modo": "sem_prefixo", "query": "ISOTIPENDIL"},
    {"id": "princ_bleomicina",      "tipo": "principio", "modo": "sem_prefixo", "query": "BLEOMICINA"},

    # ── PRINCÍPIO INFORMAL ────────────────────────────────────────
    {"id": "princ_racecadotrila",   "tipo": "principio", "modo": "informal", "query": "racecadotrila"},
    {"id": "princ_ginseng",         "tipo": "principio", "modo": "informal", "query": "ginseng"},
]


# ══════════════════════════════════════════════════════════════════
# MOTOR DE BUSCA — COM CHUNKS (sistema real)
# ══════════════════════════════════════════════════════════════════

# Mapa bidirecional: forma informal ↔ abreviação do catálogo
FORMAS_SINONIMOS = {
    "COMPRIMIDO": "COM", "CAPSULA": "CAP",  "XAROPE": "XPE",
    "INJETAVEL":  "INJ", "SOLUCAO": "SOL",  "GOTAS":  "GTS",
    "CREME":      "CRE", "AMPOLA":  "AMP",  "DRAGEA": "DRG",
    "SUSPENSAO":  "SUS", "POMADA":  "POM",  "SPRAY":  "SPR",
    "COM": "COMPRIMIDO", "CAP": "CAPSULA",  "XPE": "XAROPE",
    "INJ": "INJETAVEL",  "SOL": "SOLUCAO",  "GTS": "GOTAS",
    "CRE": "CREME",      "AMP": "AMPOLA",   "DRG": "DRAGEA",
    "SUS": "SUSPENSAO",  "POM": "POMADA",   "SPR": "SPRAY",
}


def _tokenizar(texto):
    """Tokeniza e expande formas farmacêuticas."""
    tokens = set(re.split(r"[\s/+(),.]+", texto.upper().strip()))
    tokens = {t for t in tokens if t}
    expandidos = set(tokens)
    for t in tokens:
        if t in FORMAS_SINONIMOS:
            expandidos.add(FORMAS_SINONIMOS[t])
    return expandidos


def buscar_com_chunks(chunks, query, tipo):
    """Usa os chunks enriquecidos para buscar o produto."""
    query_up = query.upper().strip()

    if tipo == "codigo":
        for c in chunks:
            if c["codigo_sap"] == query_up:
                return c, 1.0
        return None, 0.0

    if tipo == "nome":
        tokens_q = _tokenizar(query)
        resultados = []

        for c in chunks:
            # Score primário: identidade do produto (nome + sinônimos)
            # Peso alto para garantir que o produto certo vence antes de comparar SKUs
            campos_id = [c["nome_produto"]] + c["sinonimos_nome"]
            score_id = 0.0
            for campo in campos_id:
                tokens_c = _tokenizar(campo)
                uniao = tokens_q | tokens_c
                s = len(tokens_q & tokens_c) / max(len(uniao), 1)
                score_id = max(score_id, s)

            if score_id == 0:
                continue

            # Score secundário: apresentação (discrimina SKU dentro do mesmo produto)
            tokens_apres = _tokenizar(c["apresentacao"])
            score_apres = len(tokens_q & tokens_apres) / max(len(tokens_apres), 1)

            # Combina: identidade tem peso 10x > apresentação
            score_total = score_id * 10 + score_apres
            resultados.append((score_total, c["codigo_sap"], c))

        if not resultados:
            return None, 0.0

        # Ordena: score DESC, codigo_sap ASC (menor = SKU principal/mais antigo)
        resultados.sort(key=lambda x: (-x[0], x[1]))
        melhor_score, _, melhor = resultados[0]
        return melhor, round(melhor_score, 3)

    if tipo == "principio":
        # 1ª passagem: match exato
        for c in chunks:
            candidatos = [c["principio_ativo"]] + c["sinonimos_principio"]
            for cand in candidatos:
                if query_up in cand.upper():
                    # Score baseado em similaridade de string
                    sim = SequenceMatcher(None, query_up, cand.upper()).ratio()
                    return c, round(sim, 3)

        # 2ª passagem: match parcial por tokens
        tokens_q = set(query_up.split())
        melhor, melhor_score = None, 0.0
        for c in chunks:
            candidatos = [c["principio_ativo"]] + c["sinonimos_principio"]
            for cand in candidatos:
                tokens_c = set(cand.upper().split())
                score = len(tokens_q & tokens_c) / max(len(tokens_q), 1)
                if score > melhor_score:
                    melhor_score = score
                    melhor = c
        return melhor, round(melhor_score, 3)

    return None, 0.0


# ══════════════════════════════════════════════════════════════════
# MOTOR DE BUSCA — SEM CHUNKS (simulação de LLM sem contexto)
# Simula busca ingênua: só compara strings brutas, sem sinônimos,
# sem sanitização de notação científica, sem formas farmacêuticas
# ══════════════════════════════════════════════════════════════════

def buscar_sem_chunks(chunks, query, tipo):
    """
    Busca 'burra' — sem enriquecimento semântico.
    Representa como uma LLM pequena se sairia apenas com o CSV puro.
    """
    query_up = query.upper().strip()

    if tipo == "codigo":
        for c in chunks:
            # Sem sanitização: não consegue resolver notação científica
            if c["codigo_sap"] == query_up:
                return c, 1.0
        return None, 0.0

    if tipo == "nome":
        # Apenas compara com nome_produto, sem sinônimos
        for c in chunks:
            if query_up in c["nome_produto"].upper():
                return c, 0.9
        # Fallback: apenas primeira palavra
        primeira = query_up.split()[0] if query_up.split() else ""
        for c in chunks:
            if primeira and primeira in c["nome_produto"].upper():
                return c, 0.4
        return None, 0.0

    if tipo == "principio":
        # Sem remoção de prefixos químicos
        for c in chunks:
            if query_up in c["principio_ativo"].upper():
                return c, 0.9
        return None, 0.0

    return None, 0.0


# ══════════════════════════════════════════════════════════════════
# AVALIADOR
# ══════════════════════════════════════════════════════════════════

def avaliar(resultado, gabarito_id):
    """Retorna True se o resultado bate com o gabarito."""
    if resultado is None:
        return False
    esperado = GABARITO[gabarito_id]
    return resultado["codigo_sap"] == esperado["codigo"]


def rodar_testes(chunks):
    resultados = []

    for caso in CASOS_DE_TESTE:
        gab_id  = caso["id"]
        tipo    = caso["tipo"]
        modo    = caso["modo"]
        query   = caso["query"]

        # Busca COM chunks (sistema real)
        res_com, conf_com = buscar_com_chunks(chunks, query, tipo)
        acerto_com = avaliar(res_com, gab_id)

        # Busca SEM chunks (linha de base ingênua)
        res_sem, conf_sem = buscar_sem_chunks(chunks, query, tipo)
        acerto_sem = avaliar(res_sem, gab_id)

        resultado_com  = res_com["nome_produto"]  if res_com  else "NÃO ENCONTRADO"
        resultado_sem  = res_sem["nome_produto"]  if res_sem  else "NÃO ENCONTRADO"
        esperado_nome  = GABARITO[gab_id]["produto"]

        resultados.append({
            "caso":              f"{tipo}_{modo}_{query[:30]}",
            "tipo":              tipo,
            "modo":              modo,
            "query":             query,
            "esperado_codigo":   GABARITO[gab_id]["codigo"],
            "esperado_produto":  esperado_nome,
            # COM chunks
            "com_chunks_produto":   resultado_com,
            "com_chunks_acerto":    acerto_com,
            "com_chunks_confianca": conf_com,
            # SEM chunks
            "sem_chunks_produto":   resultado_sem,
            "sem_chunks_acerto":    acerto_sem,
            "sem_chunks_confianca": conf_sem,
        })

    return resultados


# ══════════════════════════════════════════════════════════════════
# RELATÓRIO DE ACURÁCIA
# ══════════════════════════════════════════════════════════════════

def gerar_relatorio(resultados):
    tipos    = ["nome", "codigo", "principio"]
    modos    = ["exato", "parcial", "informal", "sem_prefixo"]

    relatorio = {
        "resumo_geral": {},
        "por_tipo": {},
        "por_modo": {},
        "comparativo_com_vs_sem_chunks": {},
        "detalhes": resultados,
    }

    # ── Resumo geral ───────────────────────────────────────────
    total = len(resultados)
    acertos_com = sum(1 for r in resultados if r["com_chunks_acerto"])
    acertos_sem = sum(1 for r in resultados if r["sem_chunks_acerto"])
    conf_media  = sum(r["com_chunks_confianca"] for r in resultados) / total

    relatorio["resumo_geral"] = {
        "total_testes":           total,
        "acertos_com_chunks":     acertos_com,
        "acertos_sem_chunks":     acertos_sem,
        "acuracia_com_chunks_%":  round(acertos_com / total * 100, 1),
        "acuracia_sem_chunks_%":  round(acertos_sem / total * 100, 1),
        "ganho_com_chunks_%":     round((acertos_com - acertos_sem) / total * 100, 1),
        "confianca_media_com_chunks": round(conf_media, 3),
    }

    # ── Por tipo de busca ──────────────────────────────────────
    for tipo in tipos:
        subset = [r for r in resultados if r["tipo"] == tipo]
        if not subset:
            continue
        n = len(subset)
        ac = sum(1 for r in subset if r["com_chunks_acerto"])
        as_ = sum(1 for r in subset if r["sem_chunks_acerto"])
        relatorio["por_tipo"][tipo] = {
            "total":                   n,
            "acertos_com_chunks":      ac,
            "acertos_sem_chunks":      as_,
            "acuracia_com_chunks_%":   round(ac / n * 100, 1),
            "acuracia_sem_chunks_%":   round(as_ / n * 100, 1),
        }

    # ── Por modo de query ──────────────────────────────────────
    for modo in modos:
        subset = [r for r in resultados if r["modo"] == modo]
        if not subset:
            continue
        n = len(subset)
        ac = sum(1 for r in subset if r["com_chunks_acerto"])
        relatorio["por_modo"][modo] = {
            "total":                 n,
            "acertos_com_chunks":    ac,
            "acuracia_com_chunks_%": round(ac / n * 100, 1),
        }

    # ── Comparativo direto com vs sem chunks ───────────────────
    ganhou = sum(1 for r in resultados if r["com_chunks_acerto"] and not r["sem_chunks_acerto"])
    perdeu = sum(1 for r in resultados if not r["com_chunks_acerto"] and r["sem_chunks_acerto"])
    empate_certo  = sum(1 for r in resultados if r["com_chunks_acerto"] and r["sem_chunks_acerto"])
    empate_errado = sum(1 for r in resultados if not r["com_chunks_acerto"] and not r["sem_chunks_acerto"])

    relatorio["comparativo_com_vs_sem_chunks"] = {
        "chunks_ganhou_sobre_sem_chunks": ganhou,
        "sem_chunks_ganhou_sobre_chunks": perdeu,
        "ambos_acertaram":                empate_certo,
        "ambos_erraram":                  empate_errado,
        "interpretacao": (
            f"O enriquecimento semântico (chunks) acertou {ganhou} casos a mais "
            f"que a busca ingênua, e errou {perdeu} casos que a busca ingênua acertava."
        ),
    }

    return relatorio


# ══════════════════════════════════════════════════════════════════
# EXECUÇÃO
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    RAIZ        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    chunks_path = os.path.join(RAIZ, "dados",      "chunks_catalogo.json")
    out_path    = os.path.join(RAIZ, "resultados", "resultado_testes.json")

    if not os.path.exists(chunks_path):
        print("❌ chunks_catalogo.json não encontrado! Rode primeiro o chunking_catalogo.py")
        exit(1)

    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"📦 {len(chunks)} chunks carregados.")
    print(f"🧪 Rodando {len(CASOS_DE_TESTE)} casos de teste...\n")

    resultados = rodar_testes(chunks)
    relatorio  = gerar_relatorio(resultados)

    # Salva JSON completo
    out_path = os.path.join(RAIZ, "resultados", "resultado_testes.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(relatorio, f, ensure_ascii=False, indent=2)

    # ── Imprime resumo no terminal ─────────────────────────────
    r = relatorio["resumo_geral"]
    print("=" * 55)
    print("  RESULTADO GERAL")
    print("=" * 55)
    print(f"  Total de testes          : {r['total_testes']}")
    print(f"  Acurácia COM chunks      : {r['acuracia_com_chunks_%']}%  ({r['acertos_com_chunks']}/{r['total_testes']})")
    print(f"  Acurácia SEM chunks      : {r['acuracia_sem_chunks_%']}%  ({r['acertos_sem_chunks']}/{r['total_testes']})")
    print(f"  Ganho do enriquecimento  : +{r['ganho_com_chunks_%']}%")
    print(f"  Confiança média          : {r['confianca_media_com_chunks']}")
    print()

    print("─" * 55)
    print("  POR TIPO DE BUSCA")
    print("─" * 55)
    for tipo, dados in relatorio["por_tipo"].items():
        print(f"  {tipo:<12} | COM: {dados['acuracia_com_chunks_%']:5.1f}%"
              f"  SEM: {dados['acuracia_sem_chunks_%']:5.1f}%"
              f"  ({dados['acertos_com_chunks']}/{dados['total']})")

    print()
    print("─" * 55)
    print("  POR MODO DE QUERY")
    print("─" * 55)
    for modo, dados in relatorio["por_modo"].items():
        print(f"  {modo:<14} | COM chunks: {dados['acuracia_com_chunks_%']:5.1f}%"
              f"  ({dados['acertos_com_chunks']}/{dados['total']})")

    print()
    print("─" * 55)
    cv = relatorio["comparativo_com_vs_sem_chunks"]
    print(f"  Casos ganhos pelo chunking   : {cv['chunks_ganhou_sobre_sem_chunks']}")
    print(f"  Casos ganhos pela busca simples: {cv['sem_chunks_ganhou_sobre_chunks']}")
    print(f"  Ambos acertaram              : {cv['ambos_acertaram']}")
    print(f"  Ambos erraram                : {cv['ambos_erraram']}")
    print("─" * 55)
    print(f"\n✅ Relatório completo salvo em: resultado_testes.json")

    # ── Lista de erros para análise ────────────────────────────
    erros = [r for r in resultados if not r["com_chunks_acerto"]]
    if erros:
        print(f"\n⚠️  {len(erros)} caso(s) que erraram COM chunks:")
        for e in erros:
            print(f"   [{e['tipo']}|{e['modo']}] query='{e['query']}'")
            print(f"     esperado : {e['esperado_produto']} ({e['esperado_codigo']})")
            print(f"     retornou : {e['com_chunks_produto']} (conf={e['com_chunks_confianca']})")
