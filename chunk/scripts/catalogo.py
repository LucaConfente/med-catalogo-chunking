#!/usr/bin/env python3
"""
chunking_catalogo.py
====================
Pipeline completo de chunking semântico para catálogo de medicamentos.

Gera dois arquivos JSON:
  1. chunks_catalogo.json  — chunks enriquecidos para busca LLM
  2. orcamento_exemplo.json — orçamentos simulados para as 3 mensagens de exemplo
"""

import pandas as pd
import json
import re
import os

# ══════════════════════════════════════════════════════════════════
# TABELA DE ICMS POR UF
# Fonte: regras de preço fabricante (PF) e consumidor (PMC)
# ══════════════════════════════════════════════════════════════════

# Mapa UF → alíquota e qual coluna de preço usar (PF e PMC)
ICMS_UF = {
    "SP": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "MG": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "RS": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "PR": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "SC": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "DF": {"aliq": "12",   "pf": "ICMS 12 %  (PF)", "pmc": "ICMS 12 % (PMC)"},
    "RJ": {"aliq": "20",   "pf": "ICMS 20 % (PF)",  "pmc": "ICMS 20 % (PMC)"},
    "BA": {"aliq": "20",   "pf": "ICMS 20 % (PF)",  "pmc": "ICMS 20 % (PMC)"},
    "PE": {"aliq": "20",   "pf": "ICMS 20 % (PF)",  "pmc": "ICMS 20 % (PMC)"},
    "CE": {"aliq": "20",   "pf": "ICMS 20 % (PF)",  "pmc": "ICMS 20 % (PMC)"},
    "AM": {"aliq": "20",   "pf": "ICMS 18 % (ALC) AM/AP (PF)", "pmc": "ICMS 18 % (ALC) AM/AP (PMC)"},
    "AP": {"aliq": "20",   "pf": "ICMS 18 % (ALC) AM/AP (PF)", "pmc": "ICMS 18 % (ALC) AM/AP (PMC)"},
    "GO": {"aliq": "17",   "pf": "ICMS 17 % (PF)",  "pmc": "ICMS 17 % (PMC)"},
    "MT": {"aliq": "17",   "pf": "ICMS 17 % (PF)",  "pmc": "ICMS 17 % (PMC)"},
    "MS": {"aliq": "17",   "pf": "ICMS 17 % (PF)",  "pmc": "ICMS 17 % (PMC)"},
    "PA": {"aliq": "17",   "pf": "ICMS 17 % (PF)",  "pmc": "ICMS 17 % (PMC)"},
    "AC": {"aliq": "17",   "pf": "ICMS 17 % (ALC) AC/RR (PF)", "pmc": "ICMS 17 % (ALC) AC/RR (PMC)"},
    "RR": {"aliq": "17",   "pf": "ICMS 17 % (ALC) AC/RR (PF)", "pmc": "ICMS 17 % (ALC) AC/RR (PMC)"},
    "RO": {"aliq": "17,5", "pf": "ICMS 17,5 % (ALC) RO (PF)", "pmc": "ICMS 17,5 % (ALC) RO (PMC)"},
}

# UFs sem regra específica usam ICMS 0% (preço sem imposto embutido)
DEFAULT_PF  = "ICMS 0 % (PF)"
DEFAULT_PMC = "ICMS 0 % (PMC)"


# ══════════════════════════════════════════════════════════════════
# MÓDULO — UTILITÁRIOS DE LIMPEZA
# ══════════════════════════════════════════════════════════════════

def corrigir_notacao_cientifica(valor):
    """Converte '1,0573E+12' → '1057300000000' (string inteira limpa)."""
    try:
        s = str(valor).strip()
        if not s or s.lower() == "nan":
            return ""
        if "E+" in s.upper() or "E-" in s.upper():
            num = float(s.replace(",", "."))
            return str(int(num))
        return s
    except Exception:
        return str(valor).strip()


def _num(val):
    """Converte valor monetário brasileiro (string com vírgula) para float."""
    s = str(val).strip()
    if not s or s.lower() in ("nan", "-", ""):
        return 0.0
    s = s.replace(".", "").replace(",", ".")
    try:
        return round(float(s), 2)
    except Exception:
        return 0.0


# ══════════════════════════════════════════════════════════════════
# MÓDULO — EXTRATORES SEMÂNTICOS
# ══════════════════════════════════════════════════════════════════

def extrair_dosagem(nome):
    """Extrai dosagens como '200MG', '12/400MCG', '120ML' do nome do produto."""
    padrao = r"\d+(?:[,./]\d+)?(?:MG|MCG|ML|UI|%|G)\b"
    return re.findall(padrao, nome, re.IGNORECASE)


def extrair_forma_farmaceutica(nome, apresentacao):
    """Mapeia abreviações para formas farmacêuticas legíveis."""
    formas = {
        "COM": "comprimido",
        "CAP": "capsula",
        "XPE": "xarope",
        "INJ": "injetavel",
        "SOL": "solucao",
        "PO":  "po oral",
        "GTS": "gotas",
        "CRE": "creme",
        "GEL": "gel",
        "AMP": "ampola",
        "CPR": "comprimido",
        "DRG": "dragea",
        "SUS": "suspensao",
        "POM": "pomada",
        "SPR": "spray",
    }
    texto = (nome + " " + apresentacao).upper()
    resultado = []
    for abrev, forma in formas.items():
        if re.search(r'\b' + abrev + r'\b', texto):
            resultado += [forma, abrev.lower()]
    return list(set(resultado))


def gerar_sinonimos_nome(nome):
    """Gera variações do nome comercial para aumentar recall na busca."""
    sinonimos = {nome}
    # Remove conteúdo entre parênteses: 'BIOMAG 15MG CAP BLX30 (B2)' → 'BIOMAG 15MG CAP BLX30'
    sem_par = re.sub(r"\(.*?\)", "", nome).strip()
    if sem_par:
        sinonimos.add(sem_par)
    partes = nome.split()
    if len(partes) >= 2:
        sinonimos.add(" ".join(partes[:2]))  # primeiras 2 palavras
    if partes:
        sinonimos.add(partes[0])             # só o nome comercial raiz
    return [s for s in sinonimos if s]


def gerar_sinonimos_principio(principio):
    """Remove prefixos químicos e separa princípios ativos compostos."""
    sinonimos = {principio}
    prefixos = [
        "CLORIDRATO DE ", "SULFATO DE ", "FOSFATO DE ",
        "BROMETO DE ", "MALEATO DE ", "TARTARATO DE ",
        "BESILATO DE ", "MESILATO DE ",
    ]
    for pref in prefixos:
        if principio.upper().startswith(pref):
            sinonimos.add(principio[len(pref):])

    # Princípios compostos: 'A; B' ou 'A + B'
    sep = None
    if ";" in principio:
        sep = ";"
    elif "+" in principio:
        sep = "+"
    if sep:
        for parte in principio.split(sep):
            parte = parte.strip()
            if parte:
                sinonimos.add(parte)
    return [s for s in sinonimos if s]


def resolver_preco_uf(row, uf, tipo_cliente):
    """
    Retorna o preço unitário correto baseado em UF e tipo de cliente.
    - Pessoa Física / Consumidor final → PMC
    - Pessoa Jurídica / Revenda → PF
    Fallback: se a coluna ideal estiver vazia/zero, usa o menor preço não-zero disponível.
    """
    regra = ICMS_UF.get(uf.upper() if uf else "", None)
    if regra:
        col = regra["pmc"] if tipo_cliente == "PF" else regra["pf"]
    else:
        col = DEFAULT_PMC if tipo_cliente == "PF" else DEFAULT_PF

    preco = _num(row.get(col, 0))

    # Fallback: coluna ideal zerada → busca melhor preço disponível no mesmo canal
    if preco == 0.0:
        canal = "PMC" if tipo_cliente == "PF" else "PF"
        candidatas = [v for k, v in row.items() if f"({canal})" in k and _num(v) > 0]
        if candidatas:
            preco = min(_num(v) for v in candidatas)

    return preco


# ══════════════════════════════════════════════════════════════════
# MÓDULO 1 — GERAÇÃO DE CHUNKS
# ══════════════════════════════════════════════════════════════════

def gerar_chunks(csv_path):
    df = pd.read_csv(
        csv_path,
        sep=";",
        decimal=",",
        dtype=str,
        encoding="utf-8-sig",
        on_bad_lines="skip",
        engine="python",
    )
    df.columns = df.columns.str.strip()

    print(f"📋 Colunas encontradas: {df.columns.tolist()}")
    print(f"📦 Total de linhas no CSV: {len(df)}\n")

    chunks = []
    for _, row in df.iterrows():
        nome = str(row.get("FAMÍLIA", "")).strip()
        if not nome or nome.lower() == "nan":
            continue

        codigo    = corrigir_notacao_cientifica(row.get("CÓDIGO SAP", ""))
        ean       = corrigir_notacao_cientifica(row.get("CÓDIGO EAN", ""))
        registro  = corrigir_notacao_cientifica(row.get("REGISTRO MS", ""))
        ggrem     = corrigir_notacao_cientifica(row.get("GGREM", ""))
        apresent  = str(row.get("APRESENTAÇÃO", "")).strip()
        principio = str(row.get("PRINCIPIO ATIVO", "")).strip()
        qtde      = str(row.get("QTDE", "")).strip()
        um        = str(row.get("UM", "")).strip()
        tarja     = str(row.get("TARJA", "")).strip()
        lista     = str(row.get("LISTA", "")).strip()
        regime    = str(row.get("REGIME DE PREÇOS", "")).strip()

        sinonimos_nome     = gerar_sinonimos_nome(nome)
        sinonimos_principio = gerar_sinonimos_principio(principio)
        dosagens           = extrair_dosagem(nome)
        formas             = extrair_forma_farmaceutica(nome, apresent)

        # Preços: todos os níveis de ICMS, PF e PMC
        precos = {
            "PF": {
                "ICMS_0":    _num(row.get("ICMS 0 % (PF)", 0)),
                "ICMS_12":   _num(row.get("ICMS 12 %  (PF)", 0)),
                "ICMS_17":   _num(row.get("ICMS 17 % (PF)", 0)),
                "ICMS_17_5": _num(row.get("ICMS 17,5 % (PF)", 0)),
                "ICMS_18":   _num(row.get("ICMS 18 %  (PF)", 0)),
                "ICMS_20":   _num(row.get("ICMS 20 % (PF)", 0)),
                "ICMS_17_ALC_AC_RR": _num(row.get("ICMS 17 % (ALC) AC/RR (PF)", 0)),
                "ICMS_17_5_ALC_RO":  _num(row.get("ICMS 17,5 % (ALC) RO (PF)", 0)),
                "ICMS_18_ALC_AM_AP": _num(row.get("ICMS 18 % (ALC) AM/AP (PF)", 0)),
            },
            "PMC": {
                "ICMS_0":    _num(row.get("ICMS 0 % (PMC)", 0)),
                "ICMS_12":   _num(row.get("ICMS 12 % (PMC)", 0)),
                "ICMS_17":   _num(row.get("ICMS 17 % (PMC)", 0)),
                "ICMS_17_5": _num(row.get("ICMS 17,5 % (PMC)", 0)),
                "ICMS_18":   _num(row.get("ICMS 18 %  (PMC)", 0)),
                "ICMS_20":   _num(row.get("ICMS 20 % (PMC)", 0)),
                "ICMS_17_ALC_AC_RR": _num(row.get("ICMS 17 % (ALC) AC/RR (PMC)", 0)),
                "ICMS_17_5_ALC_RO":  _num(row.get("ICMS 17,5 % (ALC) RO (PMC)", 0)),
                "ICMS_18_ALC_AM_AP": _num(row.get("ICMS 18 % (ALC) AM/AP (PMC)", 0)),
            },
        }

        # Texto de busca rico — otimizado para LLMs de pequeno porte
        texto_busca = (
            f"Produto: {nome}. "
            f"Código SAP: {codigo}. "
            f"EAN: {ean}. "
            f"Princípio ativo: {principio}. "
            f"Apresentação: {apresent}. "
            f"Dosagens: {', '.join(dosagens)}. "
            f"Formas farmacêuticas: {', '.join(formas)}. "
            f"Laboratório: {str(row.get('EMPRESA', '')).strip()}. "
            f"Sinônimos: {', '.join(sinonimos_nome + sinonimos_principio)}."
        )

        chunk = {
            # ── Identificação ──────────────────────────────────────
            "codigo_sap":         codigo,
            "codigo_ean":         ean,
            "registro_ms":        registro,
            "ggrem":              ggrem,
            "ncm":                str(row.get("NCM (CLASS FISCAL)", "")).strip(),

            # ── Dados do produto ───────────────────────────────────
            "nome_produto":       nome,
            "apresentacao":       apresent,
            "quantidade_embalagem": qtde,
            "unidade_medida":     um,
            "principio_ativo":    principio,
            "laboratorio":        str(row.get("EMPRESA", "")).strip(),
            "unidade_negocio":    str(row.get("UNIDADE DE NEGÓCIO", "")).strip(),
            "tipo_medicamento":   str(row.get("TIPO DE MEDICAMENTO", "")).strip(),

            # ── Classificação regulatória ──────────────────────────
            "tarja":              tarja,
            "lista":              lista,
            "regime_precos":      regime,
            "pis":                _num(row.get("% Pis", 0)),
            "cofins":             _num(row.get("% Cofins", 0)),
            "ipi":                _num(row.get("IPI", 0)),

            # ── Enriquecimento semântico ───────────────────────────
            "dosagens":           dosagens,
            "formas_farmaceuticas": formas,
            "sinonimos_nome":     sinonimos_nome,
            "sinonimos_principio": sinonimos_principio,

            # ── Preços por nível de ICMS ───────────────────────────
            "precos":             precos,

            # ── Texto indexável ────────────────────────────────────
            "texto_busca":        texto_busca,
        }
        chunks.append(chunk)

    return chunks


# ══════════════════════════════════════════════════════════════════
# MÓDULO 2 — BUSCA E GERAÇÃO DE ORÇAMENTO
# ══════════════════════════════════════════════════════════════════

def buscar_por_codigo(chunks, codigo):
    """Busca exata por código SAP."""
    codigo = str(codigo).strip()
    for c in chunks:
        if c["codigo_sap"] == codigo:
            return c
    return None


def buscar_por_nome(chunks, nome_buscado):
    """
    Busca por similaridade no nome comercial e seus sinônimos.
    Retorna o chunk com maior número de tokens coincidentes.
    """
    nome_buscado = nome_buscado.upper().strip()
    tokens_busca = set(nome_buscado.split())

    melhor_chunk = None
    melhor_score = 0

    for c in chunks:
        candidatos = [c["nome_produto"]] + c["sinonimos_nome"]
        for candidato in candidatos:
            tokens_candidato = set(candidato.upper().split())
            intersecao = tokens_busca & tokens_candidato
            score = len(intersecao)
            if score > melhor_score:
                melhor_score = score
                melhor_chunk = c

    return melhor_chunk if melhor_score > 0 else None


def buscar_por_principio(chunks, principio_buscado):
    """Busca por princípio ativo e seus sinônimos."""
    principio_buscado = principio_buscado.upper().strip()

    for c in chunks:
        candidatos = [c["principio_ativo"]] + c["sinonimos_principio"]
        for candidato in candidatos:
            if principio_buscado in candidato.upper():
                return c
    return None


def _resolver_preco_chunk(chunk, uf, tipo_cliente):
    """
    Resolve o preço correto direto da estrutura do chunk.
    - tipo_cliente 'PF' (Pessoa Física/consumidor) → tabela PMC
    - tipo_cliente 'PJ' / 'Revenda'               → tabela PF
    Fallback: menor preço não-zero da tabela correta.
    """
    canal = "PMC" if tipo_cliente == "PF" else "PF"
    tabela = chunk["precos"][canal]

    chave_por_uf = {
        "SP": "ICMS_12",  "MG": "ICMS_12",  "RS": "ICMS_12",
        "PR": "ICMS_12",  "SC": "ICMS_12",  "DF": "ICMS_12",
        "RJ": "ICMS_20",  "BA": "ICMS_20",  "PE": "ICMS_20",  "CE": "ICMS_20",
        "GO": "ICMS_17",  "MT": "ICMS_17",  "MS": "ICMS_17",  "PA": "ICMS_17",
        "AC": "ICMS_17_ALC_AC_RR", "RR": "ICMS_17_ALC_AC_RR",
        "RO": "ICMS_17_5_ALC_RO",
        "AM": "ICMS_18_ALC_AM_AP", "AP": "ICMS_18_ALC_AM_AP",
    }
    chave = chave_por_uf.get(uf.upper() if uf else "", "ICMS_0")
    preco = tabela.get(chave, 0.0)

    # Fallback: se zerado, pega o menor preço não-zero da mesma tabela
    if preco == 0.0:
        candidatos = [v for v in tabela.values() if v > 0]
        preco = min(candidatos) if candidatos else 0.0

    return preco


def montar_item_orcamento(chunk, quantidade, uf, tipo_cliente):
    """Monta um item do orçamento com preço correto para a UF e tipo de cliente."""
    preco_unit = _resolver_preco_chunk(chunk, uf, tipo_cliente)
    return {
        "produto":         chunk["nome_produto"],
        "codigo":          chunk["codigo_sap"],
        "principio_ativo": chunk["principio_ativo"],
        "quantidade":      quantidade,
        "preco_unitario":  preco_unit,
        "preco_total":     round(preco_unit * quantidade, 2),
    }


def gerar_orcamentos_exemplo(chunks):
    """
    Simula os 3 orçamentos de exemplo do enunciado do trabalho.
    """
    orcamentos = {}

    # ── Mensagem 1: busca por NOME ─────────────────────────────────
    # Cliente: JoseFarmacia — Rio de Janeiro — RJ → PJ → usa PF (preço ao canal)
    pedido_nome = [
        ("ACICLOVIR 200MG COM BLX25", 10),
        ("ALENIA 12/400MCG POINAL CAP FRX60+INAL", 10),
        ("BIOMAG 15MG CAP BLX30 (B2)", 10),
    ]
    itens_nome = []
    for nome_buscado, qtd in pedido_nome:
        chunk = buscar_por_nome(chunks, nome_buscado)
        if chunk:
            itens_nome.append(montar_item_orcamento(chunk, qtd, uf="RJ", tipo_cliente="PJ"))
        else:
            itens_nome.append({"produto": nome_buscado, "erro": "não encontrado"})

    orcamentos["mensagem_1_por_nome"] = {
        "estrategia_busca": "Busca por nome comercial com tokenização e match de sinônimos",
        "cliente": {"nome": "JoseFarmacia", "tipo": "PJ", "uf": "RJ"},
        "itens": itens_nome,
        "total": round(sum(i.get("preco_total", 0) for i in itens_nome), 2),
    }

    # ── Mensagem 2: busca por CÓDIGO ───────────────────────────────
    pedido_codigo = [
        ("1000001", 10),
        ("1003649", 20),
        ("1006490", 30),
        ("1003648", 40),
    ]
    itens_codigo = []
    for cod, qtd in pedido_codigo:
        chunk = buscar_por_codigo(chunks, cod)
        if chunk:
            # Cliente não informou UF nem tipo → usa ICMS 0 (PF genérico)
            itens_codigo.append(montar_item_orcamento(chunk, qtd, uf="", tipo_cliente="PJ"))
        else:
            itens_codigo.append({"codigo": cod, "erro": "não encontrado"})

    orcamentos["mensagem_2_por_codigo"] = {
        "estrategia_busca": "Busca exata por código SAP (após sanitizar notação científica)",
        "cliente": {"tipo": "PJ", "uf": "não informada"},
        "itens": itens_codigo,
        "total": round(sum(i.get("preco_total", 0) for i in itens_codigo), 2),
    }

    # ── Mensagem 3: busca por PRINCÍPIO ATIVO ──────────────────────
    pedido_principio = [
        ("CLORIDRATO DE ISOTIPENDIL", 10),
        ("RACECADOTRIL", 20),          # nota: enunciado grafou "RACECADOTRILA"
        ("SULFATO DE BLEOMICINA", 30),
        ("PANAX GINSENG; ASSOCIAÇÕES", 40),
    ]
    itens_principio = []
    for princ, qtd in pedido_principio:
        chunk = buscar_por_principio(chunks, princ)
        if chunk:
            itens_principio.append(montar_item_orcamento(chunk, qtd, uf="", tipo_cliente="PJ"))
        else:
            itens_principio.append({"principio_ativo": princ, "erro": "não encontrado"})

    orcamentos["mensagem_3_por_principio"] = {
        "estrategia_busca": "Busca por princípio ativo com remoção de prefixos químicos e match em sinônimos",
        "cliente": {"tipo": "PJ", "uf": "não informada"},
        "itens": itens_principio,
        "total": round(sum(i.get("preco_total", 0) for i in itens_principio), 2),
    }

    return orcamentos


# ══════════════════════════════════════════════════════════════════
# EXECUÇÃO PRINCIPAL
# ══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    RAIZ     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(RAIZ, "dados",      "Catalogo-Produtos.csv")

    if not os.path.exists(csv_path):
        print("❌ Arquivo Catalogo-Produtos.csv não encontrado!")
        exit(1)

    # ── 1. Gerar chunks ──────────────────────────────────────
    print("⏳ Gerando chunks semânticos...")
    chunks = gerar_chunks(csv_path)

    json_chunks = os.path.join(RAIZ, "dados", "chunks_catalogo.json")
    with open(json_chunks, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"✅ {len(chunks)} chunks salvos em: {json_chunks}")

    # ── 2. Gerar orçamentos de exemplo ───────────────────────
    print("\n⏳ Gerando orçamentos de exemplo...")
    orcamentos = gerar_orcamentos_exemplo(chunks)

    json_orc = os.path.join(RAIZ, "dados", "orcamento_exemplo.json")
    with open(json_orc, "w", encoding="utf-8") as f:
        json.dump(orcamentos, f, ensure_ascii=False, indent=2)
    print(f"✅ Orçamentos salvos em: {json_orc}")

    # ── Resumo ───────────────────────────────────────────────
    print("\n📊 Resumo dos orçamentos:")
    for msg, dados in orcamentos.items():
        total       = dados["total"]
        encontrados = sum(1 for i in dados["itens"] if "erro" not in i)
        total_itens = len(dados["itens"])
        print(f"  {msg}: {encontrados}/{total_itens} produtos | Total: R$ {total:.2f}")
