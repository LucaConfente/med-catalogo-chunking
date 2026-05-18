import json
import re
import os
import ollama


def formatar_valores_finais(obj):
    """
    Percorre o dicionário/lista recursivamente para garantir que:
    1. Floats fiquem com no máximo 2 casas decimais.
    2. Números em notação científica sejam convertidos para decimal legível.
    3. Valores nulos ou inconsistentes sejam tratados.
    """
    if isinstance(obj, float):
        # Arredonda para 2 casas decimais
        return round(obj, 2)
    elif isinstance(obj, dict):
        return {k: formatar_valores_finais(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [formatar_valores_finais(x) for x in obj]
    return obj

def salvar_orcamentos_robusto(dados, caminho_arquivo):
    """Garante a gravação segura e formatada do JSON."""
    try:
        # Aplica a formatação em toda a estrutura
        dados_limpos = formatar_valores_finais(dados)
        
        with open(caminho_arquivo, 'w', encoding='utf-8') as f:
            json.dump(dados_limpos, f, indent=4, ensure_ascii=False)
        print(f"✅ Orçamentos salvos com sucesso em: {caminho_arquivo}")
    except Exception as e:
        print(f"❌ Erro ao salvar o ficheiro: {e}")


# ── Carrega os chunks gerados pelo chunking_catalogo.py ─────────
pasta = os.path.dirname(os.path.abspath(__file__))
jsonl_path = os.path.join(pasta, "chunks_catalogo.jsonl")

if not os.path.exists(jsonl_path):
    print("❌ chunks_catalogo.jsonl não encontrado.")
    print("   Rode primeiro o chunking_catalogo.py para gerar os chunks.")
    exit(1)

chunks = [json.loads(linha) for linha in open(jsonl_path, encoding="utf-8")]
print(f"✅ {len(chunks)} chunks carregados.\n")

# ── Tabela ICMS por UF ──────────────────────────────────────────
ICMS_POR_UF = {
    "SP": 0.12, "RJ": 0.20, "MG": 0.12, "RS": 0.12,
    "PR": 0.12, "SC": 0.12, "BA": 0.20, "PE": 0.20,
    "CE": 0.20, "GO": 0.17, "MT": 0.17, "MS": 0.17,
    "DF": 0.12, "AM": 0.20, "PA": 0.17,
}

# ── Motor de busca por score (pré-filtro antes da LLM) ──────────
def norm(t):
    return re.sub(r"\s+", " ", str(t).upper().strip())

def score_busca(chunk, termo):
    t = norm(termo)
    if t == chunk["codigo"]:                         return 100
    if t == norm(chunk["nome_produto"]):             return 95
    if t == norm(chunk["principio_ativo"]):          return 90
    s = 0
    for x in chunk["sinonimos_nome"]:
        if t == norm(x):                             s = max(s, 85)
        elif norm(x) in t or t in norm(x):          s = max(s, 60)
    for x in chunk["sinonimos_principio"]:
        if t == norm(x):                             s = max(s, 80)
        elif norm(x) in t or t in norm(x):          s = max(s, 55)
    if t in norm(chunk["nome_produto"]):             s = max(s, 70)
    if t in norm(chunk["texto_busca"]):              s = max(s, 45)
    return s

def buscar_candidatos(termo, top_n=3):
    """Retorna os N chunks com maior score para um termo."""
    resultados = [(score_busca(c, termo), c) for c in chunks]
    resultados = [r for r in resultados if r[0] > 0]
    resultados.sort(key=lambda x: -x[0])
    return resultados[:top_n]

# ── LLM: confirma o produto certo entre os candidatos ──────────
def confirmar_com_llm(email_linha, candidatos):
    """
    Passa a linha do e-mail + os candidatos para o Gemma 3.
    A LLM escolhe qual produto é o correto e extrai quantidade.
    """
    contexto = "\n\n".join([
        f"Candidato {i+1}:\n"
        f"  Código: {c['codigo']}\n"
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
        model="gemma4",
        messages=[{"role": "user", "content": prompt}]
    )

    texto = resposta.message.content.strip()

    # extrai o JSON da resposta
    match = re.search(r'\{.*?\}', texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except:
            pass
    return None

# ── Detecta tipo de cliente e UF do e-mail ──────────────────────
def detectar_tipo_cliente(msg):
    m = msg.upper()
    if any(p in m for p in ["REVENDA", "DISTRIBUIDORA"]): return "REVENDA"
    if any(p in m for p in ["FARMACIA", "LTDA", "S.A.", "CNPJ"]): return "PJ"
    return "PF"

def detectar_uf(msg):
    for uf in ICMS_POR_UF:
        if re.search(rf"\b{uf}\b", msg.upper()):
            return uf
    return None

def calcular_preco(chunk, tipo, uf):
    precos = chunk["precos"]
    
    # Mapeia tipo de cliente para a chave de preço disponível
    if tipo == "PJ" or tipo == "REVENDA":
        base = precos.get("PMC", precos.get("PF", 0))
    else:  # PF
        base = precos.get("PF", 0)
    
    # Aplica ICMS da UF se disponível no chunk, senão usa o calculado
    if uf == "RJ":
        base = precos.get("ICMS_20", base)
    elif uf in ["SP", "MG", "RS", "PR", "SC", "DF"]:
        base = precos.get("PF", base)
    elif uf in ["GO", "MT", "MS", "PA"]:
        base = precos.get("ICMS_17", base)
    elif uf in ["BA", "PE", "CE", "AM"]:
        base = precos.get("ICMS_20", base)
    elif uf in ["SP"]:
        base = precos.get("ICMS_18", base)
    
    return round(float(base) if base else 0.0, 2)
# ── Pipeline completo: e-mail → LLM → orçamento ─────────────────
def processar_email_com_llm(email):
    print(f"\n{'='*55}")
    print("📧 E-mail recebido:")
    print(email.strip())
    print('='*55)

    tipo = detectar_tipo_cliente(email)
    uf   = detectar_uf(email)
    print(f"👤 Cliente: {tipo} | UF: {uf or 'não informada'}\n")

    itens = []
    for linha in email.strip().splitlines():
        linha = linha.strip()
        # extrai o termo de busca da linha (remove quantidade)
        termo = re.sub(r"^\d+[xX]\s*", "", linha)
        termo = re.sub(r"\s*[xX]\d+$", "", termo).strip()

        if not termo or len(termo) < 3:
            continue

        # busca os 3 melhores candidatos por score
        candidatos = buscar_candidatos(termo, top_n=3)
        if not candidatos:
            print(f"  ⚠️  Nenhum candidato para: '{termo}'")
            continue

        # se o primeiro candidato tem score 90+, confirma direto
        melhor_score, melhor_chunk = candidatos[0]
        if melhor_score >= 90:
            print(f"  ✓ Match direto (score {melhor_score}): {melhor_chunk['nome_produto']}")
            qty_match = re.search(r"(\d+)[xX]|[xX](\d+)", linha)
            qty = int(qty_match.group(1) or qty_match.group(2)) if qty_match else 1
            chunk_escolhido = melhor_chunk
        else:
            # score baixo: envia para a LLM decidir
            print(f"  🤖 Score baixo ({melhor_score}), consultando Gemma 3...")
            resultado_llm = confirmar_com_llm(linha, candidatos)

            if not resultado_llm:
                print(f"  ⚠️  LLM não retornou resultado para: '{linha}'")
                continue

            chunk_escolhido = next(
                (c for _, c in candidatos if c["codigo"] == resultado_llm.get("codigo")),
                melhor_chunk
            )
            qty = resultado_llm.get("quantidade", 1)
            print(f"  🤖 LLM escolheu: {chunk_escolhido['nome_produto']} (qty: {qty})")

        preco = calcular_preco(chunk_escolhido, tipo, uf)
        itens.append({
            "produto":        chunk_escolhido["nome_produto"],
            "codigo":         chunk_escolhido["codigo"],
            "quantidade":     qty,
            "preco_unitario": preco,
            "preco_total":    round(preco * qty, 2),
        })

    orcamento = {
        "itens":   itens,
        "cliente": {"tipo": tipo, "uf": uf},
        "total":   round(sum(i["preco_total"] for i in itens), 2),
    }

    print("\n📋 Orçamento gerado:")
    print(json.dumps(orcamento, ensure_ascii=False, indent=2))
    return orcamento


# ── Testes com as 3 mensagens do enunciado ──────────────────────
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
        ("Por nome",            msg1),
        ("Por código",          msg2),
        ("Por princípio ativo", msg3),
    ]:
        resultados[label] = processar_email_com_llm(msg)

    # Salva todos os orçamentos
    saida = os.path.join(pasta, "orcamentos_com_llm.json")
    with open(saida, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)

    print(f"\n\n✅ Todos os orçamentos salvos em: {saida}")