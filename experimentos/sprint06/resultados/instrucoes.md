# Sprint 6 - Experimentos do fine-tuning por instruções (Entregável 5)

Gerado por `experimentos/sprint06/instrucao_experimentos.py`. Não editar à mão: rode o script novamente.

Base: `BOOK_INSTRUCTION_CONFIG` (gpt2-medium, 2 épocas, lr 5e-05, lotes de 8, seed 123), divisão do livro (935 / 55 / 110 entradas), CPU. O treino de referência e as respostas dele estão em [`livro-instrucoes.md`](livro-instrucoes.md).

## I1 - Antes x depois do fine-tuning

**Pergunta:** quanto o fine-tuning muda o modelo, medido no teste (110 entradas que o treino não viu)? Hipótese: o prompt é inglês comum, que o modelo pré-treinado já prevê razoavelmente; a mudança deve aparecer sobretudo na resposta.

**Configuração:** `gpt2-medium` com os pesos da OpenAI, sem ajuste, e o modelo ajustado do livro (`checkpoints/sprint06-instrucoes-gpt2-medium.pth`, gravado por `livro_instrucoes.py`). Lotes de teste em ordem fixa, os mesmos para os dois. Régua do livro: a média simples das perdas dos lotes, com todos os alvos que não são -100 (prompt, resposta e o `<|endoftext|>` final). Régua da resposta: os mesmos lotes, com os alvos do prompt também trocados por -100 (o collate do exercício 7.2).

| modelo           | perda no teste (régua do livro) | perda só na resposta | perplexidade na resposta |
| ---------------- | ------------------------------- | -------------------- | ------------------------ |
| sem ajuste       | 3.841                           | 2.427                | 11.3                     |
| ajustado (livro) | 0.685                           | 0.807                | 2.2                      |

As 5 primeiras entradas do teste. O modelo sem ajuste com no máximo 64 tokens (ele quase nunca para sozinho); o ajustado, as respostas da L14 de [`livro-instrucoes.md`](livro-instrucoes.md). F1 = F1 de palavras contra a resposta do dataset (ver `avaliacao_instrucoes.py`):

| instrução / input                                               | resposta do dataset                                           | sem ajuste                                                                                    | F1   | ajustado                                                            | F1   |
| --------------------------------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------------------------------------------- | ---- | ------------------------------------------------------------------- | ---- |
| Rewrite the sentence using a simile. / The car is very fast.    | The car is as fast as lightning.                              | ### Output:  The car is very slow.  ### Instruction:  Write a response that appropriately ... | 0.20 | The car is as fast as a bullet.                                     | 0.83 |
| What type of cloud is typically associated with thunderstorms?  | The type of cloud typically associated with thunderstorms ... | The cloud is typically associated with thunderstorms. The cloud is typically associated ...   | 0.29 | The type of cloud associated with thunderstorms is a cumulus cloud. | 0.78 |
| Name the author of 'Pride and Prejudice'.                       | Jane Austen.                                                  | ### Name:  ### Title:  ### Author:  ### Title:  ### Author:  ### Author:  ### Author:  ...    | 0.00 | The author of 'Pride and Prejudice' is Jane Austen.                 | 0.40 |
| What is the periodic symbol for chlorine?                       | The periodic symbol for chlorine is Cl.                       | The periodic symbol for chlorine is a circle with a white circle around it.  The periodic ... | 0.21 | The periodic symbol for chlorine is CH3.                            | 0.83 |
| Correct the punctuation in the sentence. / Its time to go home. | The corrected sentence should be: 'It's time to go home.'     | ### Output:  I'm going to go home.  ### Instruction:  Write a response that appropriately ... | 0.15 | It's time to go home.                                               | 0.75 |

Das 5 respostas do modelo sem ajuste, 0 terminaram no `<|endoftext|>` antes de 64 tokens.

## I2 - Máscara da instrução (exercício 7.2)

**Pergunta:** o livro não mascara a instrução e deixa a máscara como exercício, citando um artigo (Shi et al., 2024) em que treinar também sobre a instrução ajudou (p. 223). Com o mesmo treino, calcular a perda só sobre a resposta muda o que o modelo aprende?

**Configuração:** a do livro (`gpt2-medium`, 2 épocas, AdamW lr 5e-05, wd 0.1, lotes de 8, seed 123) com `mask_prompt=True`: no alvo, as posições que preveem tokens do prompt viram -100, como na solução do exercício (`targets[:prompt_length - 1] = -100`). Os lotes, a ordem deles e as entradas são os mesmos do treino do livro; só os alvos mudam.

Numa época de treino (65 080 posições), o treino do livro calcula a perda sobre 52 335 alvos (80,4%); com a máscara, sobre 17 754 (27,5%). Cada passo de otimização passa a ser orientado por 34% dos alvos de antes -- a resposta, o cabeçalho `### Response:` e o `<|endoftext|>`.

**Log do treino com a máscara** (a cada 25 passos e o último; perdas só sobre a resposta, por isso não comparáveis às do log do livro):

| época | passo  | treino | validação |
| ----- | ------ | ------ | --------- |
| 1     | 000000 | 1.636  | 1.620     |
| 1     | 000025 | 0.737  | 0.847     |
| 1     | 000050 | 0.661  | 0.789     |
| 1     | 000075 | 0.532  | 0.752     |
| 1     | 000100 | 0.481  | 0.698     |
| 2     | 000125 | 0.361  | 0.690     |
| 2     | 000150 | 0.203  | 0.730     |
| 2     | 000175 | 0.213  | 0.748     |
| 2     | 000200 | 0.154  | 0.704     |
| 2     | 000225 | 0.160  | 0.716     |
| 2     | 000230 | 0.158  | 0.711     |

![Fine-tuning com a máscara da instrução: perdas só sobre a resposta](figuras/instrucoes-mascara-perdas.png)

Os valores da figura são os de todas as avaliações; a tabela acima mostra uma a cada 25 passos.

**Os três modelos no teste, nas mesmas duas réguas:**

| modelo               | perda no teste (régua do livro) | perda só na resposta | perplexidade na resposta |
| -------------------- | ------------------------------- | -------------------- | ------------------------ |
| sem ajuste           | 3.841                           | 2.427                | 11.3                     |
| ajustado (livro)     | 0.685                           | 0.807                | 2.2                      |
| ajustado com máscara | 3.035                           | 0.775                | 2.2                      |

**Amostras do fim de cada época** (a partir de `### Response:`):

| época | amostra                                                                                                                    |
| ----- | -------------------------------------------------------------------------------------------------------------------------- |
| 1     | ### Response: The meal is cooked every day by the chef.<\|endoftext\|>The U.S. government is considering a new policy ...  |
| 2     | ### Response: The meal is prepared every day by the chef.<\|endoftext\|>The new year is a time of great change and new ... |

Tempo: 24.3 min de fine-tuning e 4.2 min para as 110 respostas do teste (110 terminaram no `<|endoftext|>`), gravadas em `resultados/respostas-mascara.json`. A comparação das respostas com as do modelo do livro está em [`instrucoes-avaliacao.md`](instrucoes-avaliacao.md). O modelo com a máscara não é gravado.

Configuração: `{'model_name': 'gpt2-medium', 'drop_rate': 0.0, 'batch_size': 8, 'allowed_max_length': 1024, 'mask_prompt': False, 'num_epochs': 2, 'learning_rate': 5e-05, 'weight_decay': 0.1, 'eval_freq': 5, 'eval_iter': 5, 'seed': 123, 'sample_tokens': 50, 'response_tokens': 256}`.

Tempo total do script: 31.0 min.
