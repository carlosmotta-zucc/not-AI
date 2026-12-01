# Sprint 6 - Experimentos do fine-tuning para classificação (Entregável 3)

Gerado por `experimentos/sprint06/classificacao_experimentos.py`. Não editar à mão: rode o script novamente.

Base de todas as variantes: `BOOK_CLASSIFICATION_CONFIG` (GPT-2 small, lr 5e-05, 5 épocas, lotes de 8, seed 123), divisão do livro (1045 / 149 / 300 mensagens), CPU. Acurácias nos conjuntos inteiros.

## F1 - Quais camadas treinar

**Pergunta:** o livro libera a cabeça, a norma final e o último bloco (figura 6.10). O que se perde liberando menos, e o que se ganha liberando o modelo inteiro (exercício 6.2)?

**Configuração:** `BOOK_CLASSIFICATION_CONFIG` com `trainable_blocks` e `train_final_norm` variando; mesma cabeça inicial (seed 123), mesma ordem dos lotes.

| variante                 | parâmetros treináveis | do total | estado do AdamW | tempo do fine-tuning | por passo (com avaliações) | perda de validação final |
| ------------------------ | --------------------- | -------- | --------------- | -------------------- | -------------------------- | ------------------------ |
| só a cabeça              | 1 538                 | 0,0012%  | 12 kB           | 6.8 min              | 627 ms                     | 0.644                    |
| cabeça + norma final     | 3 074                 | 0,0025%  | 24 kB           | 6.9 min              | 639 ms                     | 0.643                    |
| último bloco (livro)     | 7 090 946             | 5,70%    | 54 MB           | 8.5 min              | 781 ms                     | 0.074                    |
| modelo inteiro (ex. 6.2) | 124 441 346           | 100,00%  | 949 MB          | 21.3 min             | 1965 ms                    | 0.107                    |

| variante                 | treino | validação | teste  | IC 95% do teste | F1 (teste) | erros no teste |
| ------------------------ | ------ | --------- | ------ | --------------- | ---------- | -------------- |
| só a cabeça              | 79,13% | 74,50%    | 80,67% | 75,8% a 84,7%   | 0.831      | 58             |
| cabeça + norma final     | 79,33% | 74,50%    | 81,00% | 76,2% a 85,0%   | 0.834      | 57             |
| último bloco (livro)     | 97,21% | 97,32%    | 95,67% | 92,7% a 97,5%   | 0.956      | 13             |
| modelo inteiro (ex. 6.2) | 99,90% | 97,99%    | 96,67% | 94,0% a 98,2%   | 0.966      | 10             |

Referência do livro (apêndice C): 96,67% de teste com o modelo inteiro (exercício 6.2) e 95,67% com o último bloco.

![Perda de validação por variante](figuras/classificacao-camadas-perda.png)

![Acurácia de teste por parâmetros treináveis](figuras/classificacao-camadas-acuracia.png)

Os valores das duas figuras são os das tabelas acima e do histórico de cada variante:

| variante                 | época 1 | época 2 | época 3 | época 4 | época 5 |
| ------------------------ | ------- | ------- | ------- | ------- | ------- |
| só a cabeça              | 57,5%   | 75,0%   | 62,5%   | 77,5%   | 75,0%   |
| cabeça + norma final     | 55,0%   | 75,0%   | 62,5%   | 77,5%   | 75,0%   |
| último bloco (livro)     | 72,5%   | 85,0%   | 90,0%   | 97,5%   | 97,5%   |
| modelo inteiro (ex. 6.2) | 95,0%   | 95,0%   | 100,0%  | 100,0%  | 97,5%   |

## F2 - Qual posição decide a classe

**Pergunta:** o livro lê a última posição porque, com a máscara causal, é a única que viu a mensagem inteira (figura 6.12). Quanto isso vale? O exercício 6.3 treina lendo a primeira.

| variante                 | treino | validação | teste  | IC 95% do teste | F1 (teste) | erros no teste |
| ------------------------ | ------ | --------- | ------ | --------------- | ---------- | -------------- |
| último bloco (livro)     | 97,21% | 97,32%    | 95,67% | 92,7% a 97,5%   | 0.956      | 13             |
| primeiro token (ex. 6.3) | 78,17% | 77,85%    | 75,67% | 70,5% a 80,2%   | 0.768      | 73             |

Referência do livro (apêndice C): 75,00% de teste lendo o primeiro token. **Classificador trivial pelo primeiro token** (a classe mais comum, no treino, das mensagens que começam com aquele token): 77,67% de teste. O treino tem 334 primeiros tokens distintos, e 53 das 300 mensagens de teste começam com um token que o treino nunca viu (essas recebem a classe majoritária).

Com o padding até 120 tokens, a última posição é um `<|endoftext|>` em 1 044 das 1 045 mensagens de treino: só 1 preenche a janela. A decisão sai, quase sempre, do vetor de um token de padding que atendeu à mensagem inteira.

## F3 - De onde partir: pesos pré-treinados ou aleatórios

**Pergunta:** quanto do resultado vem do pré-treino? A mesma arquitetura, os mesmos dados e o mesmo treino, partindo de pesos aleatórios (`pretrained=False`, seed 123).

| variante                           | treino  | validação | teste  | IC 95% do teste | F1 (teste) | erros no teste |
| ---------------------------------- | ------- | --------- | ------ | --------------- | ---------- | -------------- |
| pré-treinado, último bloco (livro) | 97,21%  | 97,32%    | 95,67% | 92,7% a 97,5%   | 0.956      | 13             |
| pré-treinado, modelo inteiro       | 99,90%  | 97,99%    | 96,67% | 94,0% a 98,2%   | 0.966      | 10             |
| aleatório, último bloco            | 100,00% | 92,62%    | 94,00% | 90,7% a 96,2%   | 0.939      | 18             |
| aleatório, modelo inteiro          | 99,71%  | 95,97%    | 92,33% | 88,8% a 94,8%   | 0.920      | 23             |

| variante                           | parâmetros treináveis | perda de validação: início | fim   | tempo    |
| ---------------------------------- | --------------------- | -------------------------- | ----- | -------- |
| pré-treinado, último bloco (livro) | 7 090 946             | 2.392                      | 0.074 | 8.5 min  |
| pré-treinado, modelo inteiro       | 124 441 346           | 2.596                      | 0.107 | 21.3 min |
| aleatório, último bloco            | 7 090 946             | 0.958                      | 0.185 | 8.0 min  |
| aleatório, modelo inteiro          | 124 441 346           | 4.599                      | 0.162 | 21.5 min |

![Acurácia de validação, pré-treinado x aleatório](figuras/classificacao-pretreino.png)

| variante                           | época 1 | época 2 | época 3 | época 4 | época 5 |
| ---------------------------------- | ------- | ------- | ------- | ------- | ------- |
| pré-treinado, último bloco (livro) | 72,5%   | 85,0%   | 90,0%   | 97,5%   | 97,5%   |
| pré-treinado, modelo inteiro       | 95,0%   | 95,0%   | 100,0%  | 100,0%  | 97,5%   |
| aleatório, último bloco            | 85,0%   | 85,0%   | 85,0%   | 82,5%   | 87,5%   |
| aleatório, modelo inteiro          | 92,5%   | 87,5%   | 90,0%   | 90,0%   | 90,0%   |

Tempo total do script: 83.7 min.
