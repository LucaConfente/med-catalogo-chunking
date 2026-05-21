#!/usr/bin/env python3
"""
teste_ollama.py
===============
Teste direto com o Ollama.
Você digita um pedido em texto e o Gemma responde em JSON.

Uso:
    py teste_ollama.py
"""

import ollama
import json
import re

MODELO = "gemma4"  # ajuste conforme: ollama list

# ── Golden Prompt ────────────────────────────────────────────────
SYSTEM_PROMPT = """Você é um assistente de farmácia.
Quando o usuário digitar um pedido de medicamento, responda APENAS em JSON, sem explicações, sem markdown, sem texto extra.

Formato obrigatório:
{
  "produto": "nome do produto identificado",
  "quantidade": número inteiro,
  "observacao": "alguma dúvida ou observação curta se necessário"
}

Se não entender o pedido, responda:
{
  "produto": null,
  "quantidade": 0,
  "observacao": "não entendi o pedido"
}"""

# ── Loop de teste interativo ─────────────────────────────────────
def main():
    print("=" * 50)
    print("  TESTE DIRETO — OLLAMA + GEMMA 4")
    print("=" * 50)
    print(f"  Modelo: {MODELO}")
    print("  Digite 'sair' para encerrar\n")

    historico = []

    while True:
        try:
            entrada = input("Você: ").strip()
        except KeyboardInterrupt:
            print("\nEncerrando...")
            break

        if entrada.lower() in ("sair", "exit", "quit"):
            print("Encerrando...")
            break

        if not entrada:
            continue

        # Adiciona mensagem ao histórico
        historico.append({"role": "user", "content": entrada})

        try:
            resposta = ollama.chat(
                model=MODELO,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *historico
                ]
            )

            texto = resposta.message.content.strip()

            # Tenta parsear como JSON
            texto_limpo = re.sub(r"```(?:json)?", "", texto).replace("```", "").strip()
            match = re.search(r"\{.*?\}", texto_limpo, re.DOTALL)

            print(f"\nGemma (raw): {texto}")

            if match:
                try:
                    dados = json.loads(match.group())
                    print(f"Gemma (JSON): {json.dumps(dados, ensure_ascii=False, indent=2)}")
                except json.JSONDecodeError:
                    print("⚠️  Resposta não é JSON válido")
            else:
                print("⚠️  Nenhum JSON encontrado na resposta")

            print()

            # Adiciona resposta ao histórico
            historico.append({"role": "assistant", "content": texto})

        except Exception as e:
            print(f"❌ Erro: {e}")
            print("   Verifique se o Ollama está rodando: ollama serve")
            print(f"   E se o modelo existe: ollama pull {MODELO}\n")

if __name__ == "__main__":
    main()
