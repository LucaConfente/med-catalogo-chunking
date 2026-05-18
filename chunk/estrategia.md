# Estratégia de Chunking Semântico — Catálogo de Medicamentos

**Trabalho:** Chunking Semântico para Busca com LLM  
**Aluno:** Luca  
**Dataset:** Catálogo de Produtos — 981 SKUs de medicamentos

---

## 1. Objetivo

Preparar o catálogo de medicamentos em um formato que permita que uma **LLM de pequeno porte (até 4B parâmetros, ex: Gemma 4 via Ollama)** identifique corretamente produtos a partir de mensagens de e-mail em linguagem natural — seja por nome comercial, código SAP, princípio ativo, abreviações ou texto informal.

---

## 2. O Problema com o CSV Puro

O CSV original apresenta três problemas críticos para uso direto por uma LLM pequena:

| Problema | Exemplo no CSV | Impacto |
|---|---|---|
| Notação científica nos IDs | `1,0573E+12` em vez de `1057300000000` | LLM não consegue fazer match de código |
| Vírgula como decimal | `112,63` em vez de `112.63` | Preços não são parseáveis em Python |
| Sem sinônimos nem variações | `CLORIDRATO DE ISOTIPENDIL` nunca aparece como `ISOTIPENDIL` | Busca por princípio parcial falha |

Uma LLM de 4B parâmetros tem contexto limitado e capacidade reduzida de raciocínio numérico. Sem pré-processamento, ela dependeria de pattern matching exato — o que quebra nas três situações acima.

---

## 3. Estratégia de Chunking

### 3.1 Unidade de chunk

**Cada chunk representa um SKU único** (uma linha do CSV). Não foi feita agregação por família de produto porque:

- Produtos da mesma família têm dosagens, apresentações e **preços diferentes**
- O orçamento precisa do código SAP específico, não do nome genérico
- A LLM precisa retornar um `codigo` único por item

### 3.2 Campos incluídos em cada chunk

Cada chunk contém três categorias de campos:

**Identificação:** `codigo_sap`, `codigo_ean`, `registro_ms`, `ggrem`, `ncm`  
**Dados do produto:** `nome_produto`, `apresentacao`, `principio_ativo`, `laboratorio`, `tipo_medicamento`, `tarja`, `regime_precos`  
**Preços:** estrutura `precos.PF` e `precos.PMC`, cada uma com 9 alíquotas de ICMS

### 3.3 Enriquecimento semântico

Esta é a parte central da estratégia. Para cada chunk são gerados automaticamente:

#### a) Sinônimos do nome comercial (`sinonimos_nome`)

```
"BIOMAG 15MG CAP BLX30 (B2)"
→ ["BIOMAG 15MG CAP BLX30 (B2)", "BIOMAG 15MG CAP BLX30", "BIOMAG 15MG", "BIOMAG"]
```

Regras aplicadas:
- Remove conteúdo entre parênteses `(B2)`, `(LIC)`, etc.
- Extrai primeiras 2 palavras (nome + dosagem)
- Extrai só o nome comercial raiz

#### b) Sinônimos do princípio ativo (`sinonimos_principio`)

```
"CLORIDRATO DE ISOTIPENDIL"
→ ["CLORIDRATO DE ISOTIPENDIL", "ISOTIPENDIL"]

"BUDESONIDA; FUMARATO DE FORMOTEROL"
→ ["BUDESONIDA; FUMARATO DE FORMOTEROL", "BUDESONIDA", "FUMARATO DE FORMOTEROL", "FORMOTEROL"]
```

Regras aplicadas:
- Remove prefixos químicos: `CLORIDRATO DE`, `SULFATO DE`, `FOSFATO DE`, `MALEATO DE`, etc.
- Separa princípios compostos pelo delimitador `;` ou `+`
- Remove prefixos dos compostos separados

#### c) Dosagens e formas farmacêuticas

```
"ACEBROFILINA 25MG XPE FR PETX120ML"
→ dosagens: ["25MG", "120ML"]
→ formas: ["xarope", "xpe"]
```

#### d) Texto de busca (`texto_busca`)

Campo de texto plano que concatena todos os campos relevantes em uma frase legível, otimizado para recuperação por similaridade:

```
"Produto: ACEBROFILINA. Código SAP: 1003649. EAN: 7896180000000.
Princípio ativo: ACEBROFILINA. Apresentação: ACEBROFILINA 25MG XPE FR PETX120ML.
Dosagens: 25MG, 120ML. Formas farmacêuticas: xarope, xpe.
Laboratório: BIOSINTÉTICA. Sinônimos: ACEBROFILINA 25MG, ACEBROFILINA."
```

---

## 4. Estratégia de Busca

O sistema implementa três motores de busca especializados:

### 4.1 Busca por código SAP

Busca exata após sanitização. Converte `1,0573E+12` → `1057300000000` antes de comparar. **Acurácia: 100%**

### 4.2 Busca por nome comercial

Usa **similaridade de Jaccard por tokens**:

```
score = |tokens_query ∩ tokens_candidato| / |tokens_query ∪ tokens_candidato|
```

Compara contra `apresentacao` (campo mais específico) e depois contra `sinonimos_nome`. Retorna o chunk com maior score. **Acurácia: 81.2%** (os 19% restantes são ambiguidade de SKU — ex: ALENIA 12/400 tem 14 variações no catálogo)

### 4.3 Busca por princípio ativo

Duas passagens:
1. **Match por substring:** `"ISOTIPENDIL" in "CLORIDRATO DE ISOTIPENDIL"` → encontra direto via sinônimos
2. **Fallback por tokens Jaccard:** para queries parciais ou com erros

Inclui remoção automática de prefixos químicos. **Acurácia: 100%**

---

## 5. Resolução de Preço por UF e Tipo de Cliente

A aplicação do ICMS correto é uma regra de negócio crítica:

| Tipo de cliente | Tabela usada |
|---|---|
| Pessoa Física (consumidor final) | PMC (Preço Máximo ao Consumidor) |
| Pessoa Jurídica / Revenda | PF (Preço de Fábrica) |

A UF determina a alíquota:

| UF | Alíquota | Observação |
|---|---|---|
| SP, MG, RS, PR, SC, DF | 12% | Padrão Sul/Sudeste |
| RJ, BA, PE, CE | 20% | Padrão Nordeste + RJ |
| GO, MT, MS, PA | 17% | Centro-Oeste + PA |
| AC, RR | 17% | Alíquota ALC (Área de Livre Comércio) |
| RO | 17,5% | Alíquota ALC específica |
| AM, AP | 18% | Alíquota ALC |

**Fallback:** quando a coluna correta está vazia no CSV (ex: ICMS 12% PF não preenchido para alguns produtos), o sistema usa o menor preço não-zero da mesma tabela.

---

## 6. Resultados da Bateria de Testes

### 6.1 Acurácia geral

| Sistema | Acertos | Acurácia |
|---|---|---|
| **COM chunks enriquecidos** | 30/33 | **90,9%** |
| SEM chunks (busca ingênua) | 28/33 | 84,8% |
| **Ganho do enriquecimento** | +2 casos | **+6,1%** |

### 6.2 Por tipo de busca

| Tipo | COM chunks | SEM chunks |
|---|---|---|
| Busca por código | 100,0% | 100,0% |
| Busca por princípio ativo | 100,0% | 100,0% |
| Busca por nome | **81,2%** | 68,8% |

### 6.3 Por modo de query (COM chunks)

| Modo | Acurácia |
|---|---|
| Exato (ex: "ACICLOVIR 200MG COM BLX25") | 100,0% |
| Sem prefixo químico (ex: "ISOTIPENDIL") | 100,0% |
| Informal (ex: "aciclovir comprimido") | 83,3% |
| Parcial (ex: "ALENIA 12/400") | 50,0% |

### 6.4 Análise dos erros

Os 3 casos que erraram têm a mesma causa raiz: **ambiguidade de SKU**. O catálogo possui produtos com nome comercial idêntico em múltiplas variações:

- **ALENIA 12/400MCG POINAL CAP FRX60+INAL** → existem 3 SKUs quase idênticos (1002220, 1006368, 1006373). Sem o código específico, qualquer busca parcial é ambígua.
- **BIOMAG 15MG** → existem 2 SKUs (BLX30 e BLX60). A query parcial não discrimina a quantidade de cápsulas.

**Conclusão:** esses não são falhas do sistema de chunking — são casos de **ambiguidade genuína** no catálogo. A solução correta é pedir o código ao cliente quando a busca retorna múltiplos candidatos com score igual.

---

## 7. Limitações e Próximos Passos

| Limitação | Solução sugerida |
|---|---|
| Ambiguidade em nomes genéricos | Retornar lista de candidatos para o usuário confirmar |
| Busca por texto informal com typo | Adicionar distância de Levenshtein |
| Sem embeddings vetoriais | Integrar sentence-transformers para busca semântica real |
| LLM local não testada diretamente | Integrar via Ollama API para comparação real |

---

## 8. Estrutura de Arquivos Entregues

```
chunk/
├── chunking_catalogo.py    # Pipeline de geração dos chunks
├── testes_acuracia.py      # Bateria de 33 testes automatizados
├── chunks_catalogo.json    # 981 chunks enriquecidos
├── orcamento_exemplo.json  # 3 orçamentos simulados (nome / código / princípio)
├── resultado_testes.json   # Relatório completo de acurácia
├── estrategia_chunking.md  # Este documento
└── requirements.txt        # Dependências Python
```
