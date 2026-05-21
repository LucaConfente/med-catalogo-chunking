import json
import re
import os
import ollama

# ════════════════════════════════════════════════════════
# CONFIGURAÇÃO — ajuste o nome do modelo conforme o seu
# Ollama. Verifique com: ollama list
# ════════════════════════════════════════════════════════
import json
import re
import os
import ollama

MODELO_LLM = "gemma4"

# ── Caminhos ─────────────────────────────────────────────
RAIZ       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_PATH  = os.path.join(RAIZ, "dados",      "chunks_catalogo.json")
SAIDA_PATH = os.path.join(RAIZ, "resultados", "orcamentos_com_llm.json")  


def formatar_valores_finais(obj):
    """Percorre recursivamente garantindo floats com 2 casas decimais."""
    if isinstance(obj, float):
        return round(obj, 2)
    elif isinstance(obj, dict):
        return {k: formatar_valores_finais(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [formatar_valores_finais(x) for x in obj]
    return obj


def salvar_orcamentos(dados, caminho_arquivo):
    """Grava o JSON de orçamentos de forma segura e formatada."""
    try:
        dados_limpos = formatar_valores_finais(dados)
        with open(caminho_arquivo, "w", encoding="utf-8") as f:
            json.dump(dados_limpos, f, indent=4, ensure_ascii=False)
        print(f"✅ Orçamentos salvos em: {caminho_arquivo}")
    except Exception as e:
        print(f"❌ Erro ao salvar: {e}")


# ── Carrega os chunks ────────────────────────────────────
pasta      = os.path.dirname(os.path.abspath(__file__))

# ✅ CORRIGIDO: lê .json (não .jsonl)

if not os.path.exists(JSON_PATH):
    print("❌ chunks_catalogo.json não encontrado.")
    print("   Rode primeiro o catalogo.py para gerar os chunks.")
    exit(1)

with open(JSON_PATH, encoding="utf-8") as f:
    chunks = json.load(f)

print(f"✅ {len(chunks)} chunks carregados.\n")


# ── Tabela ICMS por UF ───────────────────────────────────
ICMS_CHAVE_POR_UF = {
    "SP": "ICMS_12", "MG": "ICMS_12", "RS": "ICMS_12",
    "PR": "ICMS_12", "SC": "ICMS_12", "DF": "ICMS_12",
    "RJ": "ICMS_20", "BA": "ICMS_20", "PE": "ICMS_20", "CE": "ICMS_20",
    "GO": "ICMS_17", "MT": "ICMS_17", "MS": "ICMS_17", "PA": "ICMS_17",
    "AC": "ICMS_17_ALC_AC_RR", "RR": "ICMS_17_ALC_AC_RR",
    "RO": "ICMS_17_5_ALC_RO",
    "AM": "ICMS_18_ALC_AM_AP", "AP": "ICMS_18_ALC_AM_AP",
}


# ── Motor de busca por score (pré-filtro antes da LLM) ──
def norm(t):
    return re.sub(r"\s+", " ", str(t).upper().strip())


def score_busca(chunk, termo):
    t = norm(termo)
    # ✅ CORRIGIDO: chave correta é "codigo_sap"
    if t == chunk["codigo_sap"]:                       return 100
    if t == norm(chunk["nome_produto"]):               return 95
    if t == norm(chunk["principio_ativo"]):            return 90
    s = 0
    for x in chunk["sinonimos_nome"]:
        if t == norm(x):                               s = max(s, 85)
        elif norm(x) in t or t in norm(x):            s = max(s, 60)
    for x in chunk["sinonimos_principio"]:
        if t == norm(x):                               s = max(s, 80)
        elif norm(x) in t or t in norm(x):            s = max(s, 55)
    if t in norm(chunk["nome_produto"]):               s = max(s, 70)
    if t in norm(chunk["texto_busca"]):                s = max(s, 45)
    return s


def buscar_candidatos(termo, top_n=3):
    """Retorna os N chunks com maior score para um termo."""
    resultados = [(score_busca(c, termo), c) for c in chunks]
    resultados = [r for r in resultados if r[0] > 0]
    resultados.sort(key=lambda x: -x[0])
    return resultados[:top_n]


# ── LLM: confirma o produto certo entre os candidatos ───
def confirmar_com_llm(email_linha, candidatos):
    """
    Passa a linha do e-mail + candidatos para o Gemma.
    A LLM escolhe qual produto é o correto e extrai a quantidade.
    """
    contexto = "\n\n".join([
        f"Candidato {i+1}:\n"
        f"  Código: {c['codigo_sap']}\n"          # ✅ CORRIGIDO
        f"  {c['texto_busca']}"
        for i, (_, c) in enumerate(candidatos)
    ])

    prompt = f"""Você é um assistente de farmácia. Analise a linha do pedido e os candidatos abaixo.

Linha do pedido: "{email_linha}"

{contexto}

Responda APENAS em JSON, sem explicação, neste formato exato:
{{"codigo": "XXXXXXX", "quantidade": 0}}

Escolha o candidato mais adequado para a linha do pedido."""

    resposta = ollama.chat(
        model=MODELO_LLM,
        messages=[{"role": "user", "content": prompt}]
    )

    texto = resposta.message.content.strip()

    match = re.search(r"\{.*?\}", texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except Exception:
            pass
    return None


# ── Detecta tipo de cliente e UF do e-mail ──────────────
def detectar_tipo_cliente(msg):
    m = msg.upper()
    if any(p in m for p in ["REVENDA", "DISTRIBUIDORA"]):
        return "REVENDA"
    if any(p in m for p in ["FARMACIA", "LTDA", "S.A.", "CNPJ"]):
        return "PJ"
    return "PF"


def detectar_uf(msg):
    for uf in ICMS_CHAVE_POR_UF:
        if re.search(rf"\b{uf}\b", msg.upper()):
            return uf
    return None


def calcular_preco(chunk, tipo, uf):
    """
    ✅ CORRIGIDO: acessa precos["PF"] e precos["PMC"] corretamente.
    - PF (Pessoa Física/consumidor final) → tabela PMC
    - PJ / REVENDA                        → tabela PF
    """
    canal  = "PMC" if tipo == "PF" else "PF"
    tabela = chunk["precos"][canal]          # ✅ dict com ICMS_12, ICMS_17, etc.

    chave  = ICMS_CHAVE_POR_UF.get(uf, "ICMS_0") if uf else "ICMS_0"
    preco  = tabela.get(chave, 0.0)

    # Fallback: se zerado, usa o menor preço não-zero da tabela
    if preco == 0.0:
        candidatos = [v for v in tabela.values() if v > 0]
        preco = min(candidatos) if candidatos else 0.0

    return round(preco, 2)


# ── Pipeline completo: e-mail → busca → LLM → orçamento ─
def processar_email_com_llm(email):
    print(f"\n{'='*55}")
    print("📧 E-mail recebido:")
    print(email.strip())
    print("=" * 55)

    tipo = detectar_tipo_cliente(email)
    uf   = detectar_uf(email)
    print(f"👤 Cliente: {tipo} | UF: {uf or 'não informada'}\n")

    itens = []
    for linha in email.strip().splitlines():
        linha = linha.strip()

        # Extrai o termo de busca (remove quantidade)
        termo = re.sub(r"^\d+[xX]\s*", "", linha)
        termo = re.sub(r"\s*[xX]\d+$", "", termo).strip()

        if not termo or len(termo) < 3:
            continue

        candidatos = buscar_candidatos(termo, top_n=3)
        if not candidatos:
            print(f"  ⚠️  Nenhum candidato para: '{termo}'")
            continue

        melhor_score, melhor_chunk = candidatos[0]

        if melhor_score >= 90:
            # Score alto: confirma direto sem consultar a LLM
            print(f"  ✓ Match direto (score {melhor_score}): {melhor_chunk['nome_produto']}")
            qty_match = re.search(r"(\d+)[xX]|[xX](\d+)", linha)
            qty = int(qty_match.group(1) or qty_match.group(2)) if qty_match else 1
            chunk_escolhido = melhor_chunk
        else:
            # Score baixo: consulta o Gemma para desambiguar
            print(f"  🤖 Score baixo ({melhor_score}), consultando {MODELO_LLM}...")
            resultado_llm = confirmar_com_llm(linha, candidatos)

            if not resultado_llm:
                print(f"  ⚠️  LLM não retornou resultado para: '{linha}'")
                continue

            # ✅ CORRIGIDO: compara com "codigo_sap"
            chunk_escolhido = next(
                (c for _, c in candidatos if c["codigo_sap"] == resultado_llm.get("codigo")),
                melhor_chunk
            )
            qty = resultado_llm.get("quantidade", 1)
            print(f"  🤖 LLM escolheu: {chunk_escolhido['nome_produto']} (qty: {qty})")

        preco = calcular_preco(chunk_escolhido, tipo, uf)
        itens.append({
            "produto":        chunk_escolhido["nome_produto"],
            "codigo":         chunk_escolhido["codigo_sap"],   # ✅ CORRIGIDO
            "quantidade":     qty,
            "preco_unitario": preco,
            "preco_total":    round(preco * qty, 2),
        })

    orcamento = {
        "itens":   itens,
        "cliente": {"tipo": tipo, "uf": uf or "não informada"},
        "total":   round(sum(i["preco_total"] for i in itens), 2),
    }

    print("\n📋 Orçamento gerado:")
    print(json.dumps(orcamento, ensure_ascii=False, indent=2))
    return orcamento


# ── Testes com as 3 mensagens do enunciado ──────────────
if __name__ == "__main__":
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
        resultados[label] = processar_email_com_llm(msg)

    salvar_orcamentos(resultados, SAIDA_PATH)
    print(f"\n✅ Todos os orçamentos salvos em: {SAIDA_PATH}")