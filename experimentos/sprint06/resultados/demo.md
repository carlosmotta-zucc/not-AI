# Demonstração do modelo final

Gerado por `python demo.py --salvar`. Não editar à mão: rode o script novamente. O modelo final é um assistente que segue instruções em inglês: o `GPTModel` implementado no projeto, com os pesos pré-treinados do GPT-2 medium, ajustado por instruções. Abaixo, o caminho de uma instrução pelo pipeline inteiro, e as duas adaptações do modelo em uso.

## 1. Texto → tokens → Token IDs (Sprint 2)

A primeira instrução, no formato Alpaca do capítulo 7 e terminada no cabeçalho `### Response:`, vira 37 tokens do BPE do GPT-2. Os 12 últimos:

| token | Token ID |
| ----- | -------- |
| ` is` | 318 |
| ` the` | 262 |
| ` capital` | 3139 |
| ` of` | 286 |
| ` Denmark` | 16490 |
| `?` | 30 |
| `\n` | 198 |
| `\n` | 198 |
| `###` | 21017 |
| ` Response` | 18261 |
| `:` | 25 |
| `\n` | 198 |

## 2. Token IDs → embeddings → atenção → blocos → logits (Sprints 2 a 4)

| etapa | componente do projeto | shape |
| ----- | --------------------- | ----- |
| Token IDs | `BPETokenizer` | (1, 37) |
| embeddings de token + posição | `InputEmbedding` | (1, 37, 1024) |
| pesos de atenção do bloco 0 (16 cabeças, máscara causal) | `MultiHeadAttention` | (1, 16, 37, 37) |
| saída dos 24 blocos | `TransformerBlock` × 24 | (1, 37, 1024) |
| logits (um por token do vocabulário) | `GPTModel.out_head` | (1, 37, 50257) |

Modelo: `GPTModel` com `emb_dim` 1024, 16 cabeças, 24 blocos e contexto 1024 — 406 286 336 parâmetros, com os pesos do GPT-2 medium ajustados por instruções.

## 3. Logits → próximo token (Sprints 4 e 5)

Os 5 tokens mais prováveis para começar a resposta:

| token | probabilidade |
| ----- | ------------- |
| `The` | 99,2% |
| `D` | 0,4% |
| `Den` | 0,2% |
| `C` | 1,6e-02% |
| `There` | 1,5e-02% |

A geração repete este passo — escolhe um token, anexa ao contexto, roda o modelo de novo — até o modelo produzir o `<|endoftext|>`.

## 4. O assistente responde (Sprint 6, Entregável 5)

| instrução | entrada | resposta do modelo | parou sozinho | tempo |
| --------- | ------- | ------------------ | ------------- | ----- |
| What is the capital of Denmark? | — | The capital of Denmark is Copenhagen. | sim | 1,3 s |
| What is the plural of 'mouse'? | — | The plural of 'mouse' is 'mice'. | sim | 1,7 s |
| Correct the spelling of the following word. | recieve | The correct spelling is 'receive'. | sim | 1,7 s |
| Give a synonym for 'happy'. | — | A synonym for 'happy' is 'joyful'. | sim | 1,9 s |
| Rewrite the sentence in passive voice. | The cat chased the mouse. | The cat chased the mouse. | sim | 1,6 s |
| Translate 'thank you' into Spanish. | — | Están bien. | sim | 1,1 s |

Respostas gulosas: a mesma instrução dá sempre a mesma resposta. O ajuste ensina o formato e quando parar; o conteúdo vem do pré-treino do GPT-2 medium, e pode estar errado com a forma certa — sobretudo em tarefas que pedem transformar a frase e em outras línguas, que o GPT-2 quase não viu. Nenhuma destas instruções está no conjunto de treino do ajuste.

## 5. O classificador de spam (Sprint 6, Entregáveis 3 e 4)

| mensagem | classe | confiança |
| -------- | ------ | --------- |
| Congratulations! Your number was selected for a FREE cruise. Reply YES to claim now. | spam | 75,7% |
| Can you pick up some milk on your way home? | not spam | 99,0% |
| URGENT: your bank account has been suspended. Verify your details at secure-login.example.com | spam | 71,7% |
| I'm free tonight if you want to grab a pizza | not spam | 99,5% |

O mesmo corpo de GPT, com a cabeça de 50 257 saídas trocada por uma de 2 e só o topo da pilha ajustado: 95,67% de acerto no teste do capítulo 6.

