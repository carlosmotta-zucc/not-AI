# Sprint 6 - Exemplos do livro reproduzidos (seção 5.5 e capítulo 6)

Gerado por `experimentos/sprint06/livro_exemplos.py`. Não editar à mão: rode o script novamente.

Cada exemplo foi refeito com o código de `src/`, com a seed do livro (123) e em CPU, e comparado com o valor impresso. Valores de 4 casas conferem com tolerância de meia unidade na última casa; perdas do log, na 3ª casa; acurácias, nos dois decimais do percentual; Token IDs, contagens e textos, com igualdade exata. Fonte dos valores do livro: `tests/book_reference.py`.

## Resumo

**71 de 71 comparações conferem.**

| seção do livro | comparações | conferem |
| -------------- | ----------- | -------- |
| 5.5 | 18 | 18 |
| Ex. 5.5 | 2 | 2 |
| 6.2 | 3 | 3 |
| 6.3 | 10 | 10 |
| 6.4 | 2 | 2 |
| 6.5 | 7 | 7 |
| 6.6 | 6 | 6 |
| 6.7 | 21 | 21 |
| 6.8 | 2 | 2 |

## L1 - Seção 5.5: os pesos da OpenAI no GPTModel (p. 161-167)

**Exemplo do livro:** baixar os pesos do GPT-2 small, ajustar a configuração (contexto 1 024, bias em Q, K e V), copiar cada tensor para o lugar dele no `GPTModel` e gerar 25 tokens com top-k 50 e temperatura 1,5, seed 123.

**Como foi refeito:** `download_gpt2` (o mesmo GPT-2, publicado pela OpenAI no Hugging Face em safetensors, em vez do checkpoint do TensorFlow), `pretrained_config` e `load_gpt2_weights` de `src/pretrained/`, e o `generate()` da Sprint 4.

| grandeza        | livro                                 | obtido                                | confere |
| --------------- | ------------------------------------- | ------------------------------------- | ------- |
| `n_vocab`       | 50257                                 | 50257                                 | sim     |
| `n_ctx`         | 1024                                  | 1024                                  | sim     |
| `n_embd`        | 768                                   | 768                                   | sim     |
| `n_head`        | 12                                    | 12                                    | sim     |
| `n_layer`       | 12                                    | 12                                    | sim     |
| bias em Q, K, V | True                                  | True                                  | sim     |
| gpt2-small      | emb_dim 768, n_layers 12, n_heads 12  | emb_dim 768, n_layers 12, n_heads 12  | sim     |
| gpt2-medium     | emb_dim 1024, n_layers 24, n_heads 16 | emb_dim 1024, n_layers 24, n_heads 16 | sim     |
| gpt2-large      | emb_dim 1280, n_layers 36, n_heads 20 | emb_dim 1280, n_layers 36, n_heads 20 | sim     |
| gpt2-xl         | emb_dim 1600, n_layers 48, n_heads 25 | emb_dim 1600, n_layers 48, n_heads 25 | sim     |

A tabela de tokens do arquivo, comparada com a impressa nas p. 162-163. O NumPy imprime cada float32 com o menor decimal que o identifica, limitado a 8 casas; o valor do arquivo, formatado do mesmo jeito, tem que dar exatamente o impresso. É a prova de que o arquivo do Hugging Face traz os mesmos números do checkpoint da OpenAI que o livro baixa:

| grandeza                   | livro                                          | obtido                                         | confere |
| -------------------------- | ---------------------------------------------- | ---------------------------------------------- | ------- |
| shape de `wte`             | (50257, 768)                                   | (50257, 768)                                   | sim     |
| `wte[0]` (1º e 3 últimos)  | -0.11010301 -0.1363697 0.01506208 0.04531523   | -0.11010301 -0.1363697 0.01506208 0.04531523   | sim     |
| `wte[1]` (1º e 3 últimos)  | 0.04034033 0.08605453 0.00253983 0.04318958    | 0.04034033 0.08605453 0.00253983 0.04318958    | sim     |
| `wte[2]` (1º e 3 últimos)  | -0.12746179 0.08991534 -0.12972379 -0.08785918 | -0.12746179 0.08991534 -0.12972379 -0.08785918 | sim     |
| `wte[-3]` (1º e 3 últimos) | -0.04453601 0.10435229 0.09783269 -0.06952604  | -0.04453601 0.10435229 0.09783269 -0.06952604  | sim     |
| `wte[-2]` (1º e 3 últimos) | 0.1860082 -0.09625227 0.07847701 -0.02245961   | 0.1860082 -0.09625227 0.07847701 -0.02245961   | sim     |
| `wte[-1]` (1º e 3 últimos) | 0.05135201 0.00704835 0.15519823 0.12067825    | 0.05135201 0.00704835 0.15519823 0.12067825    | sim     |

| exemplo      | livro (p. 167)                                                                                                            | obtido                                                                                                                    | confere |
| ------------ | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- | ------- |
| texto gerado | `Every effort moves you toward finding an ideal new way to practice something!  What makes us want to be on top of that?` | `Every effort moves you toward finding an ideal new way to practice something!  What makes us want to be on top of that?` | sim     |

O modelo tem 163 037 184 parâmetros: os 124 M do GPT-2 com a tabela de tokens copiada para a cabeça de saída (sem weight tying, como no livro). O texto coincide caractere a caractere, quebras de linha inclusive.

## L2 - Exercício 5.5: perdas do GPT-2 pré-treinado sobre The Verdict (p. 305)

**Exemplo do livro:** a perda de treino e de validação do GPT-2 small com os pesos da OpenAI, sobre os loaders do capítulo 5 (contexto 256, lotes de 2, conjuntos inteiros).

| perda     | livro             | obtido            | diferença | confere |
| --------- | ----------------- | ----------------- | --------- | ------- |
| treino    | 3.754748503367106 | 3.754748953713311 | +4.5e-07  | sim     |
| validação | 3.559617757797241 | 3.559620857238770 | +3.1e-06  | sim     |

Tolerância de 1e-05: a perda de treino é a média de 9 lotes em float32, e qual sequência cai em qual lote depende do embaralhamento. Para comparação, o modelo do capítulo 5 treinado 10 épocas no próprio conto termina com validação 6.452 (p. 150); o pré-treinado, que nunca foi ajustado ao conto, fica em 3.560.

## L3 - Seções 6.2 e 6.3: o conjunto de dados e os lotes (p. 172-181)

**Exemplo do livro:** baixar o SMS Spam Collection, balancear por subamostragem (`random_state=123`), dividir 70/10/20, completar as mensagens com `<|endoftext|>` até a maior do treino e montar lotes de 8.

**Como foi refeito:** `load_sms_spam`, `balance_by_undersampling`, `random_split` e `create_classification_loaders` de `src/classification/data.py`, sem pandas: o sorteio do pandas é chamado direto no NumPy (`RandomState(123).choice`).

| grandeza                                                         | livro                                                      | obtido                                                     | confere |
| ---------------------------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------- | ------- |
| mensagens no arquivo                                             | 5 572                                                      | 5 572                                                      | sim     |
| ham / spam                                                       | 4825 / 747                                                 | 4825 / 747                                                 | sim     |
| balanceado: ham / spam                                           | 747 / 747                                                  | 747 / 747                                                  | sim     |
| Token ID do padding                                              | [50256]                                                    | [50256]                                                    | sim     |
| figura 6.6: `This is the first text message`                     | [1212, 318, 262, 717, 2420, 3275]                          | [1212, 318, 262, 717, 2420, 3275]                          | sim     |
| figura 6.6: `This is another text message`                       | [1212, 318, 1194, 2420, 3275]                              | [1212, 318, 1194, 2420, 3275]                              | sim     |
| figura 6.6: `This is the third text message, which is very long` | [1212, 318, 262, 2368, 2420, 3275, 11, 543, 318, 845, 890] | [1212, 318, 262, 2368, 2420, 3275, 11, 543, 318, 845, 890] | sim     |
| maior mensagem do treino (tokens)                                | 120                                                        | 120                                                        | sim     |
| shape de um lote de entradas                                     | (8, 120)                                                   | (8, 120)                                                   | sim     |
| shape de um lote de rótulos                                      | (8,)                                                       | (8,)                                                       | sim     |
| lotes de train                                                   | 130                                                        | 130                                                        | sim     |
| lotes de validation                                              | 19                                                         | 19                                                         | sim     |
| lotes de test                                                    | 38                                                         | 38                                                         | sim     |

Divisão: 1045 mensagens de treino, 149 de validação e 300 de teste; as 4 078 ham que o balanceamento deixou de fora não entram em nenhum dos três (o Entregável 4 as usa). O livro não imprime as mensagens de cada conjunto; a igualdade com o pandas foi conferida à parte, mensagem a mensagem, e é ela que faz os números das L6 e L7 baterem.

## L4 - Seção 6.4: o modelo pré-treinado antes do ajuste (p. 181-183)

| exemplo                                | livro                                                                                                                                                                                                                           | obtido                                                                                                                                                                                                                          | confere |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------- |
| geração gulosa, 15 tokens (p. 182)     | `Every effort moves you forward.  The first step is to understand the importance of your work`                                                                                                                                  | `Every effort moves you forward.  The first step is to understand the importance of your work`                                                                                                                                  | sim     |
| pergunta se é spam, 23 tokens (p. 183) | `Is the following text 'spam'? Answer with 'yes' or 'no': 'You are a winner you have been specially selected to receive $1000 cash or a $2000 award.'  The following text 'spam'? Answer with 'yes' or 'no': 'You are a winner` | `Is the following text 'spam'? Answer with 'yes' or 'no': 'You are a winner you have been specially selected to receive $1000 cash or a $2000 award.'  The following text 'spam'? Answer with 'yes' or 'no': 'You are a winner` | sim     |

O modelo continua o texto com fluência, mas, perguntado se a mensagem é spam, repete a pergunta em vez de responder: o pré-treino ensinou a continuar texto, não a seguir instruções.

## L5 - Seção 6.5: a cabeça de classificação (p. 183-190)

**Exemplo do livro:** congelar o modelo, trocar `out_head` por uma `Linear(768, 2)` sorteada com seed 123, liberar o último bloco e a norma final, e passar `Do you have time` pelo modelo.

| grandeza                         | livro                   | obtido                  | confere |
| -------------------------------- | ----------------------- | ----------------------- | ------- |
| Token IDs                        | [[5211, 345, 423, 640]] | [[5211, 345, 423, 640]] | sim     |
| shape da saída                   | (1, 4, 2)               | (1, 4, 2)               | sim     |
| logits da posição 0              | -1.5854 0.9904          | -1.5854 0.9904          | sim     |
| logits da posição 1              | -3.7235 7.4548          | -3.7235 7.4548          | sim     |
| logits da posição 2              | -2.2661 6.6049          | -2.2661 6.6049          | sim     |
| logits da posição 3              | -3.5983 3.9902          | -3.5983 3.9902          | sim     |
| classe prevista (última posição) | 1                       | 1                       | sim     |

Treináveis: 7 090 946 de 124 441 346 parâmetros (5,70%) -- bloco 11, norma final, cabeça (figura 6.10). O livro não imprime a contagem.

## L6 - Seção 6.6: acurácia e perda antes do fine-tuning (p. 190-194)

**Exemplo do livro:** seed 123, acurácia sobre 10 lotes de cada conjunto e, em seguida, a perda sobre 5 lotes.

| grandeza               | livro  | obtido | confere |
| ---------------------- | ------ | ------ | ------- |
| acurácia de train      | 46,25% | 46,25% | sim     |
| acurácia de validation | 45,00% | 45,00% | sim     |
| acurácia de test       | 48,75% | 48,75% | sim     |
| perda de train         | 2.453  | 2.453  | sim     |
| perda de validation    | 2.583  | 2.583  | sim     |
| perda de test          | 2.322  | 2.322  | sim     |

Acurácias perto de 50%, o acerto de quem chuta numa tarefa balanceada: a cabeça é aleatória, e o corpo pré-treinado ainda não foi orientado para a tarefa.

## L7 - Seção 6.7: o fine-tuning (p. 194-200)

**Exemplo do livro:** seed 123, AdamW com lr 5e-05 e weight decay 0.1, 5 épocas, avaliação a cada 50 passos sobre 5 lotes.

**Como foi refeito:** `finetune_classifier(BOOK_CLASSIFICATION_CONFIG, ...)` sobre o modelo da L5, depois das medições da L6 (a seed do treino vem de novo antes do otimizador, como no livro).

**Log do treino:**

| época | passo  | exemplos vistos | treino | validação | livro (treino / validação) | confere |
| ----- | ------ | --------------- | ------ | --------- | -------------------------- | ------- |
| 1     | 000000 | 8               | 2.153  | 2.392     | 2.153 / 2.392              | sim     |
| 1     | 000050 | 408             | 0.617  | 0.637     | 0.617 / 0.637              | sim     |
| 1     | 000100 | 808             | 0.523  | 0.557     | 0.523 / 0.557              | sim     |
| 2     | 000150 | 1 208           | 0.561  | 0.489     | 0.561 / 0.489              | sim     |
| 2     | 000200 | 1 608           | 0.419  | 0.397     | 0.419 / 0.397              | sim     |
| 2     | 000250 | 2 008           | 0.409  | 0.353     | 0.409 / 0.353              | sim     |
| 3     | 000300 | 2 408           | 0.333  | 0.320     | 0.333 / 0.320              | sim     |
| 3     | 000350 | 2 808           | 0.340  | 0.306     | 0.340 / 0.306              | sim     |
| 4     | 000400 | 3 208           | 0.136  | 0.200     | 0.136 / 0.200              | sim     |
| 4     | 000450 | 3 608           | 0.153  | 0.132     | 0.153 / 0.132              | sim     |
| 4     | 000500 | 4 008           | 0.222  | 0.137     | 0.222 / 0.137              | sim     |
| 5     | 000550 | 4 408           | 0.207  | 0.143     | 0.207 / 0.143              | sim     |
| 5     | 000600 | 4 808           | 0.083  | 0.074     | 0.083 / 0.074              | sim     |

**Acurácias do fim de cada época** (5 lotes de cada conjunto):

| época | treino  | validação | livro (treino / validação) | confere |
| ----- | ------- | --------- | -------------------------- | ------- |
| 1     | 70,00%  | 72,50%    | 70,00% / 72,50%            | sim     |
| 2     | 82,50%  | 85,00%    | 82,50% / 85,00%            | sim     |
| 3     | 90,00%  | 90,00%    | 90,00% / 90,00%            | sim     |
| 4     | 100,00% | 97,50%    | 100,00% / 97,50%           | sim     |
| 5     | 100,00% | 97,50%    | 100,00% / 97,50%           | sim     |

**Acurácias sobre os conjuntos inteiros** (p. 200):

| conjunto   | livro  | obtido | confere |
| ---------- | ------ | ------ | ------- |
| train      | 97,21% | 97,21% | sim     |
| validation | 97,32% | 97,32% | sim     |
| test       | 95,67% | 95,67% | sim     |

Tempo: 8.49 min em CPU (107, 100, 97, 104, 99 s por época). O livro cita 5.65 min num MacBook Air M3.

![Perdas de treino e validação (figura 6.16 do livro)](figuras/livro-perdas.png)

![Acurácias de treino e validação (figura 6.17 do livro)](figuras/livro-acuracias.png)

Os valores das duas figuras são os das tabelas acima.

O classificador ajustado foi gravado em `checkpoints/sprint06-classificador-spam.pth` (fora do controle de versão), de onde `avaliacao_experimentos.py` o lê.

## L8 - Seção 6.8: classificar mensagens novas (p. 200-202)

| mensagem                                                                                    | livro    | obtido (confiança) | confere |
| ------------------------------------------------------------------------------------------- | -------- | ------------------ | ------- |
| `You are a winner you have been specially selected to receive $1000 cash or a $2000 award.` | spam     | spam (62,2%)       | sim     |
| `Hey, just wanted to check if we're still on for dinner tonight? Let me know!`              | not spam | not spam (98,0%)   | sim     |

Tempo total do script: 11.0 min.
