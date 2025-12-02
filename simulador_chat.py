import requests
import json
import sys
import time

# --- CONFIGURAÇÕES ---
# Atenção: Se o seu uvicorn rodar na 8000, mantenha 8000 aqui.
API_URL = "http://127.0.0.1:8001/generate_answer"

# Cores
VERDE = "\033[92m"
AZUL = "\033[94m"
AMARELO = "\033[93m"
VERMELHO = "\033[91m"
CIANO = "\033[96m" # Cor para tokens
RESET = "\033[0m"

def type_effect(text):
    for char in text:
        sys.stdout.write(char)
        sys.stdout.flush()
        time.sleep(0.005) 
    print()

def main():
    print(f"{AZUL}--- SIMULADOR: ASSISTENTE DE CUIDADORES (V2) ---{RESET}")
    print("Baseado nos Guias do Ministério da Saúde (2008 e 2023).")
    print("Digite 'sair' para encerrar.\n")

    chat_history = []

    while True:
        try:
            pergunta = input(f"\n{VERDE}Você: {RESET}").strip()

            if pergunta.lower() in ['sair', 'exit', 'quit']:
                break
            
            if not pergunta:
                continue

            payload = {
                "pergunta": pergunta,
                "historico": chat_history,
                "top_k": 5 # Aumentamos para 5 para pegar mais contexto
            }

            print(f"{AZUL}(Consultando guias...){RESET}", end="\r")

            response = requests.post(API_URL, json=payload, timeout=60)
            sys.stdout.write("\033[K") 

            if response.status_code == 200:
                dados = response.json()
                resposta_ia = dados.get("resposta_final", "Sem resposta.")
                contexto = dados.get("contexto_usado", [])
                tokens = dados.get("tokens_gastos", 0)

                print(f"{AMARELO}Assistente:{RESET} ", end="")
                type_effect(resposta_ia)
                
                # --- Mostra o custo de tokens ---
                if tokens > 0:
                    print(f"{CIANO}💰 Custo: {tokens} tokens{RESET}")

                # --- Debug das Fontes ---
                if contexto:
                    print(f"\n{AZUL}[Fontes utilizadas]:{RESET}")
                    for item in contexto:
                        fonte = item.get('fonte', 'Desconhecido')
                        # Limpa quebras de linha para ficar bonito no terminal
                        trecho = item['conteudo'][:80].replace('\n', ' ')
                        print(f"  📖 {fonte}: \"{trecho}...\"")
                else:
                    print(f"\n{VERMELHO}[Aviso: Resposta sem base nos guias]{RESET}")

                chat_history.append({"role": "user", "content": pergunta})
                chat_history.append({"role": "assistant", "content": resposta_ia})
                
                if len(chat_history) > 10:
                    chat_history = chat_history[-10:]

            else:
                print(f"{VERMELHO}Erro da API: {response.text}{RESET}")

        except requests.exceptions.ConnectionError:
            print(f"{VERMELHO}Erro: A API não está rodando na porta 8000.{RESET}")
        except Exception as e:
            print(f"{VERMELHO}Erro: {e}{RESET}")

if __name__ == "__main__":
    main()