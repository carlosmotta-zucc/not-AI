# Entregável 3 — Fine-tuning para classificação

**O mesmo modelo, outra pergunta.** O GPT-2 pré-treinado responde a "qual o próximo token?". O fine-tuning do capítulo 6 o faz responder a "esta mensagem é spam?", com o mínimo de mudança: o corpo do modelo fica como está, a camada de saída é trocada por uma de duas classes, e só o topo da pilha volta a treinar. Este documento cobre a preparação dos dados em [`src/classification/data.py`](../../src/classification/data.py), a adaptação do modelo em [`model.py`](../../src/classification/model.py), o laço em [`trainer.py`](../../src/classification/trainer.py), e os experimentos sobre as três decisões do livro (quais camadas treinar, qual posição ler, de que pesos partir). Os números vêm de [`livro.md`](../../experimentos/sprint06/resultados/livro.md) (L3 a L8) e de [`classificacao.md`](../../experimentos/sprint06/resultados/classificacao.md) (F1 a F3).

---

## 1. Do próximo token à classe

O pré-treino e o fine-tuning para classificação usam a mesma arquitetura, o mesmo otimizador e a mesma função de perda. O que muda está em cinco lugares:

| | Pré-treino (Sprint 5) | Classificação (Sprint 6) |
| - | --------------------- | ------------------------ |
| Dado de treino | texto corrido, recortado em janelas | mensagens soltas, cada uma com um rótulo |
| Alvo | o token seguinte, em cada posição | a classe da mensagem, uma por sequência |
| Saída | `Linear(768 → 50 257)`, um logit por token | `Linear(768 → 2)`, um logit por classe |
| Posições usadas na perda | todas as B·T | só a última de cada sequência |
| O que se acompanha | perda e um texto gerado | perda e acurácia |

Os 10 passos da figura 6.4 viram funções do projeto:

| Passo do livro | Projeto |
| -------------- | ------- |
| 1. baixar o conjunto | `load_sms_spam` (download, SHA-256, leitura do TSV) |
| 2. pré-processar | `balance_by_undersampling`, `random_split` |
| 3. criar os data loaders | `ClassificationDataset`, `create_classification_loaders` |
| 4. inicializar o modelo | `pretrained_config` + `GPTModel` |
| 5. carregar os pesos | `load_pretrained_gpt2` ([Entregável 2](01-pesos-pre-treinados.md)) |
| 6. modificar para o fine-tuning | `add_classification_head`, `freeze_for_classification` |
| 7. funções de avaliação | `classification_loss`, `classification_accuracy`, `predict` |
| 8. fine-tuning | `train_classifier`, `finetune_classifier` |
| 9. avaliar | `binary_metrics`, `confusion_matrix` ([Entregável 4](03-avaliacao-classificacao.md)) |
| 10. usar em dado novo | `classify_text` |

`build_classifier` e `finetune_classifier` fazem os passos 4 a 8 na ordem do livro, inclusive na ordem em que o gerador global é consumido. É o que permite ao projeto reproduzir o capítulo número a número: **as 71 comparações de [`livro.md`](../../experimentos/sprint06/resultados/livro.md) conferem**, do conjunto de dados às acurácias finais.

---

## 2. Os dados

**O conjunto.** O SMS Spam Collection (UCI) tem 5 572 mensagens de texto em inglês, rotuladas `ham` (legítima, 4 825) ou `spam` (747). O arquivo é baixado uma vez para `data/`, e o SHA-256 do conteúdo é conferido a cada leitura.

**Ler o TSV como o pandas lê.** O arquivo tem 5 574 linhas e o livro obtém 5 572 mensagens. A diferença vem das aspas: 54 mensagens começam com `"`, e um leitor de CSV trata o trecho até a próxima aspa como um campo só, mesmo atravessando linhas. Uma dessas aspas nunca é fechada na mesma linha, e três linhas do arquivo viram uma mensagem `ham` só ("Keep ur problems in ur heart..." seguida de duas outras mensagens, com rótulo e tudo). É um defeito do conjunto, que o livro herda do pandas; o projeto o reproduz com o módulo `csv` da biblioteca padrão, que segue a mesma regra, para trabalhar com as mesmas mensagens. A mensagem defeituosa cai entre as `ham` descartadas pelo balanceamento, e não afeta treino, validação nem teste.

**Balancear.** O livro descarta `ham` até as duas classes empatarem: sorteia 747 das 4 825 (`df.sample(747, random_state=123)`) e junta com as 747 `spam`. O motivo declarado é simplicidade e um treino curto (p. 174). O custo é um classificador treinado num mundo com 50% de spam, quando o real tem 13,4%; o [Entregável 4](03-avaliacao-classificacao.md) mede o efeito disso com as 4 078 `ham` que sobraram, que o projeto guarda em `SpamSplits.unused_ham` em vez de jogar fora.

**Dividir.** O conjunto balanceado é embaralhado e cortado em 70% / 10% / 20%, com os tamanhos truncados como no livro: 1 045 mensagens de treino (517 spam), 149 de validação (79 spam) e 300 de teste (151 spam). Cada conjunto tem um papel: o treino ajusta os pesos, a validação acompanha o treino e orienta escolhas (épocas, camadas treináveis), e o teste só é olhado no fim. O livro divide sem remover repetições, e o conjunto tem muitas (5 169 mensagens distintas entre 5 572): 37 das 300 mensagens de teste são cópias exatas de mensagens do treino. O [Entregável 4](03-avaliacao-classificacao.md) (seção 9) mede o quanto isso infla o resultado.

**Reproduzir o sorteio sem o pandas.** As duas chamadas do livro, `df.sample(n, random_state=123)` e `df.sample(frac=1, random_state=123)`, são por dentro `numpy.random.RandomState(123).choice(N, n, replace=False)`. `sample_positions` chama exatamente isso. O `RandomState` é o gerador "legado" do NumPy, e é justamente por isso que serve: a NumPy garante a mesma sequência para a mesma seed em todas as versões. A igualdade com o pandas foi conferida à parte, mensagem a mensagem, nos três conjuntos, e um teste fixa as primeiras posições sorteadas. Nada foi acrescentado ao `requirements.txt`.

**Tokens e padding.** Mensagens de SMS são curtas: 30 tokens em média no treino, com as spam bem mais longas que as ham (41,7 contra 19,3 tokens). A mais longa do treino tem 120 tokens, e esse vira o tamanho de todas as sequências (p. 178): as mais curtas são completadas com o Token ID 50 256, o `<|endoftext|>`; validação e teste são completadas (ou cortadas) no mesmo tamanho — nenhuma delas passa de 92 tokens, então nada é cortado. O preço do padding é grande: **74,7% das posições de um lote de treino são `<|endoftext|>`**, processadas pelos 12 blocos como qualquer token.

**Os lotes.** `create_classification_loaders` monta os três `DataLoader`s do livro (listing 6.5): treino com `shuffle=True` e `drop_last=True` (130 lotes de 8; as 5 mensagens do lote incompleto ficam de fora a cada época, e são outras a cada vez), validação e teste em ordem fixa e com o último lote incompleto (19 e 38 lotes). Cada lote é um par: Token IDs `(8, 120)` e rótulos `(8,)`. Todas as contagens da seção 6.3 conferem (L3).

---

## 3. A cabeça de classificação

`add_classification_head` troca `model.out_head`, a `Linear(768 → 50 257)` sem bias que projetava o vetor de cada posição no vocabulário, por uma `Linear(768 → 2)` com bias, sorteada com a seed 123. São 38 597 376 pesos trocados por 1 538. Nada mais na arquitetura muda: o corpo continua devolvendo, em cada posição, um vetor de 768 números, e a cabeça agora os resume em 2 logits, "not spam" e "spam".

Com a cabeça sorteada, `Do you have time` dá exatamente os logits da p. 188 (`[[-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049], [-3.5983, 3.9902]]`, L5), e a última linha já "decide" spam, com a cabeça que nunca viu um rótulo. A troca da cabeça não consome o gerador global além do que o livro consome: carregar os pesos devolve o gerador ao estado em que estava, e a cabeça sai igual à do livro.

**Por que dois nós, e não um.** Numa tarefa binária bastaria um logit com sigmoide. O livro usa um por classe para continuar com a mesma `cross_entropy` do pré-treino, e o código serve sem mudança a qualquer número de classes (`num_classes` na configuração).

**Por que a última posição.** O modelo devolve 2 logits em cada uma das 120 posições, e a perda e a acurácia usam só a última (`token_index=-1`). A razão é a máscara causal da Sprint 3: a posição t só atende às posições 0..t, e a última é a única que atendeu à mensagem inteira (figura 6.12). As outras 119 posições ganham logits que ninguém usa.

Há uma consequência que o livro não comenta: com o padding no fim, **a última posição é um `<|endoftext|>` em 1 044 das 1 045 mensagens de treino** (só uma tem exatamente 120 tokens). A decisão sai, quase sempre, do vetor de um token de padding que atendeu à mensagem. O modelo aprende a usar esse token como um resumo da mensagem, e o [Entregável 4](03-avaliacao-classificacao.md) (A5) mostra que ele fica dependente do comprimento do padding com que foi treinado.

---

## 4. Congelamento e camadas treináveis

Congelar um parâmetro é marcar `requires_grad = False`: o autograd deixa de calcular o gradiente dele, e o otimizador, que só move quem tem gradiente, nunca o altera. `freeze_for_classification(model, trainable_blocks, train_final_norm)` congela tudo e libera o topo da pilha. Com os valores do livro (1 bloco e a norma final), ficam treináveis:

| Peça | Parâmetros | Treinável |
| ---- | ---------- | --------- |
| embeddings (tokens + posições) | 39 383 808 | não |
| blocos 0 a 10 | 77 966 592 | não |
| bloco 11 (atenção 2 362 368, FeedForward 4 722 432, normas 3 072) | 7 087 872 | sim |
| norma final | 1 536 | sim |
| cabeça | 1 538 | sim |
| **total** | **124 441 346** | **7 090 946 (5,70%)** |

`trainable_components` devolve a mesma informação por peça, e o L5 a confere contra a figura 6.10. A escolha do livro tem uma justificativa (quadro da p. 185): as camadas de baixo capturam estrutura geral da língua, útil para qualquer tarefa; as de cima, padrões mais específicos. Ajustar só o topo adapta o modelo à tarefa sem arriscar o que o pré-treino aprendeu, com um conjunto de treino de mil mensagens.

Três efeitos práticos, todos verificados pelos testes ou pelos experimentos:

- **O gradiente para no primeiro peso congelado.** O backward percorre o grafo de cima para baixo e não tem por que descer abaixo do bloco 11: nenhuma operação abaixo dele envolve um tensor com `requires_grad`. O teste `test_backward_nao_chega_aos_pesos_congelados` confere que os congelados terminam com `.grad = None`, e `test_congelado_nao_muda_durante_o_treino` que só os treináveis mudam depois de uma época.
- **O otimizador só conhece os treináveis.** `create_classification_optimizer` entrega ao AdamW só os parâmetros com `requires_grad`. O livro passa `model.parameters()` inteiro, e o resultado é o mesmo (o AdamW pula quem não tem gradiente), mas o estado do otimizador (m e v, dois números por peso) fica com 54 MB em vez dos 950 MB que teria com o modelo inteiro treinável.
- **O passo fica mais barato** — quanto, o F1 mede.

---

## 5. O treino

`train_classifier` é o `train_classifier_simple` do livro, que por sua vez é o laço de pré-treino da Sprint 5 com três trocas: a perda (`classification_batch_loss`, a cross-entropy na última posição contra o rótulo), a contagem de **exemplos** vistos em vez de tokens (o número de tokens de padding não diz nada sobre o quanto o modelo treinou) e, no fim de cada época, a acurácia em vez de um texto gerado. O laço não reaproveita o `train_model` da Sprint 5 porque essas três peças estão no meio dele; a estrutura é a mesma, linha a linha.

A acurácia não serve de perda: o argmax é uma escada, e mexer um pouco num peso quase nunca muda a classe prevista, então o gradiente é zero em quase todo lugar. A cross-entropy mede o quanto o modelo aposta na classe certa, anda suavemente com os pesos, e minimizá-la empurra a acurácia junto (p. 193).

**Hiperparâmetros** (`BOOK_CLASSIFICATION_CONFIG`): AdamW com lr 5·10⁻⁵ e weight decay 0,1, lotes de 8, 5 épocas (650 passos), avaliação a cada 50 passos sobre 5 lotes, seed 123, dropout 0. A taxa de aprendizado é 8 vezes menor que a do pré-treino da Sprint 5 (4·10⁻⁴): os pesos de partida já são bons, e o ajuste deve ser pequeno.

**A reprodução do livro (L7).** As 13 linhas do log, as acurácias das 5 épocas e as três acurácias finais conferem com as p. 197 e 200:

| | Livro | Projeto |
| - | ----- | ------- |
| perdas no passo 0 (treino / validação) | 2,153 / 2,392 | 2,153 / 2,392 |
| perdas no passo 600 | 0,083 / 0,074 | 0,083 / 0,074 |
| acurácias da época 5 (5 lotes) | 100,00% / 97,50% | 100,00% / 97,50% |
| acurácia final: treino / validação / teste | 97,21% / 97,32% / 95,67% | 97,21% / 97,32% / 95,67% |
| tempo | 5,65 min (MacBook Air M3) | 8,49 min (CPU do projeto) |

As perdas e acurácias são de dados que não participaram do passo em que são medidas, mas as de treino e validação **durante** o treino são estimativas sobre 5 lotes (40 mensagens): cada mensagem vale 2,5 pontos percentuais. É por isso que o treino marca 100% na época 4 e termina com 97,21% quando medido no conjunto inteiro.

![Perdas do fine-tuning](../../experimentos/sprint06/resultados/figuras/livro-perdas.png)

**Leitura das curvas.** A perda despenca nos primeiros 50 passos (de 2,15 para 0,62) e depois desce devagar, com oscilação de lote para lote. Não há sinal de sobreajuste: as perdas de treino e validação andam juntas até o fim, e a acurácia final de treino (97,21%) é praticamente a de validação (97,32%). Com 5,7% dos pesos livres e uma taxa pequena, cinco épocas não bastam para o modelo decorar 1 045 mensagens — o contrário do que a Sprint 5 viu ao treinar um modelo inteiro sobre um conto.

---

## 6. Experimentos: o que, no fine-tuning, é responsável pelo resultado

Três decisões do livro, testadas uma de cada vez com todo o resto igual ao `BOOK_CLASSIFICATION_CONFIG` (mesma divisão, mesma cabeça inicial, mesma ordem dos lotes, 5 épocas, CPU). As acurácias são sobre os conjuntos inteiros, com o intervalo de 95% do teste ([`classificacao.md`](../../experimentos/sprint06/resultados/classificacao.md)).

### 6.1 Quais camadas treinar (F1)

| Treináveis | Parâmetros | Estado do AdamW | Tempo | Por passo | Treino | Teste | IC 95% do teste | F1 |
| ---------- | ---------- | --------------- | ----- | --------- | ------ | ----- | --------------- | -- |
| só a cabeça | 1 538 (0,0012%) | 12 kB | 6,8 min | 627 ms | 79,13% | 80,67% | 75,8% a 84,7% | 0,831 |
| cabeça + norma final | 3 074 | 24 kB | 6,9 min | 639 ms | 79,33% | 81,00% | 76,2% a 85,0% | 0,834 |
| **último bloco (livro)** | 7 090 946 (5,7%) | 54 MB | 8,5 min | 781 ms | 97,21% | **95,67%** | 92,7% a 97,5% | 0,956 |
| modelo inteiro (ex. 6.2) | 124 441 346 | 949 MB | 21,3 min | 1 965 ms | 99,90% | **96,67%** | 94,0% a 98,2% | 0,966 |

![Perda de validação por camadas treináveis](../../experimentos/sprint06/resultados/figuras/classificacao-camadas-perda.png)

(As curvas de "só a cabeça" e "cabeça + norma final" coincidem quase exatamente; a de baixo fica escondida.)

**Só a cabeça não basta: 80,67%, abaixo da regra do comprimento (83%, [Entregável 4](03-avaliacao-classificacao.md)).** Com o modelo inteiro congelado, a cabeça é uma regressão logística sobre o vetor que o GPT-2 já produz na última posição — um `<|endoftext|>` (seção 3). O pré-treino nunca deu ao modelo motivo para resumir "isto é spam" nesse vetor: ele serve para prever o que vem depois do fim de um documento. A perda de validação para em 0,64 já na primeira época e não desce mais (figura): é limite de capacidade, não falta de treino. A norma final não acrescenta nada: a cabeça já absorve qualquer mudança de escala.

**Liberar o último bloco vale 15 pontos.** Com 7 M de parâmetros a mais, a atenção do bloco 11 pode reler a mensagem a partir da última posição com um critério novo — onde olhar para decidir se é spam —, e a FeedForward, transformar o que ela encontra. É o que a escolha do livro compra: reaprender o topo, mantendo as 11 camadas de baixo como estavam.

**O modelo inteiro vale mais 1 ponto, a um custo alto.** 96,67% de teste, **exatamente o valor do exercício 6.2 no apêndice C do livro** — 3 mensagens a mais que o último bloco, com os dois intervalos de confiança se sobrepondo quase inteiros. Em troca: 2,5 vezes o tempo (21,3 contra 8,5 min), 17 vezes a memória do otimizador (949 contra 54 MB) e um começo de memorização (99,90% no treino, 3,2 pontos acima do teste, contra 1,5 com o último bloco). Para este conjunto, a escolha do livro é o ponto de melhor custo-benefício.

**O custo por passo mostra onde está o trabalho.** Treinar só a cabeça custa 627 ms por passo, quase tudo do forward pelos 12 blocos; liberar um bloco acrescenta 150 ms de backward; liberar todos, mais 1,2 s. Congelar economiza tempo exatamente na proporção do backward que deixa de existir (seção 4).

### 6.2 Qual posição decide a classe (F2)

| Posição lida | Treino | Teste | IC 95% do teste | F1 |
| ------------ | ------ | ----- | --------------- | -- |
| última (o livro) | 97,21% | 95,67% | 92,7% a 97,5% | 0,956 |
| primeira (ex. 6.3) | 78,17% | 75,67% | 70,5% a 80,2% | 0,768 |
| tabela "classe mais comum de cada primeiro token" (sem modelo) | — | 77,67% | — | — |

Lendo a primeira posição, o teste cai para 75,67% (o livro dá 75,00% no apêndice C, a 2 mensagens deste valor). A última linha explica por quê. Com a máscara causal, a posição 0 só atende a si mesma: o vetor que a cabeça lê depende **só do primeiro token** da mensagem. O melhor que um classificador assim pode fazer é decorar, para cada primeiro token, a classe mais comum — e uma tabela que faz exatamente isso, contada no treino, acerta 77,67% do teste (das 300 mensagens, 53 começam com um token que o treino nunca viu). O modelo treinado lendo a primeira posição chega ao mesmo patamar: a máscara causal da Sprint 3, medida no resultado de uma tarefa.

O exercício 6.1 (completar todas as mensagens até 1 024 tokens e treinar assim) não foi refeito: com ~8,5 vezes mais posições por lote e atenção quadrática no comprimento, levaria mais de uma hora e meia em CPU. O [Entregável 4](03-avaliacao-classificacao.md) (A5) mede o lado que interessa ao uso: o modelo treinado com 120 tokens, classificando com 1 024, cai para 50%.

### 6.3 De onde partir: pesos pré-treinados ou aleatórios (F3)

A mesma arquitetura, os mesmos dados e o mesmo treino, mudando só o ponto de partida: os pesos da OpenAI, ou o sorteio de um `GPTModel` recém-criado (seed 123).

| Ponto de partida, treináveis | Treino | Validação | Teste | IC 95% do teste | F1 | Perda de validação final |
| ---------------------------- | ------ | --------- | ----- | --------------- | -- | ------------------------ |
| pré-treinado, último bloco (livro) | 97,21% | 97,32% | **95,67%** | 92,7% a 97,5% | 0,956 | 0,074 |
| pré-treinado, modelo inteiro | 99,90% | 97,99% | **96,67%** | 94,0% a 98,2% | 0,966 | 0,107 |
| aleatório, último bloco | 100,00% | 92,62% | 94,00% | 90,7% a 96,2% | 0,939 | 0,185 |
| aleatório, modelo inteiro | 99,71% | 95,97% | 92,33% | 88,8% a 94,8% | 0,920 | 0,162 |

![Acurácia de validação, pré-treinado × aleatório](../../experimentos/sprint06/resultados/figuras/classificacao-pretreino.png)

O resultado contraria a expectativa, e por isso vale lê-lo com cuidado. **O modelo sem pré-treino chega perto**: 94,0% com o último bloco livre e 92,3% com o modelo inteiro. A vantagem do pré-treino na acurácia de teste é de 1,7 e 4,3 pontos — 5 e 13 mensagens. No primeiro par, os intervalos de confiança se sobrepõem quase inteiros; no segundo, quase nada (94,0% a 94,8%).

Por que tão pouco? Porque esta tarefa é, em boa parte, **lexical**: as linhas de base sem modelo já acertavam 83% pelo comprimento e 78% pelo primeiro token, e as palavras de uma spam típica ("FREE", "txt", "prize", números de telefone curtos) quase a denunciam sozinhas. E mesmo um GPT aleatório tem como enxergar palavras: o fluxo residual da Sprint 4 carrega o embedding de cada token, aleatório mas fixo e diferente para cada token, até o último bloco. Uma atenção treinável no topo aprende a procurar os tokens de spam nesse fluxo, sem saber nada de inglês.

**Onde o pré-treino aparece é na generalização.** Os dois modelos aleatórios terminam com 99,7% a 100% no treino e 92% a 94% no teste: 6 a 7 pontos de distância, a assinatura da memorização. Os pré-treinados ficam a 1,5 e 3,2 pontos. A perda de validação final (5 lotes) dos pré-treinados é 1,5 a 2,5 vezes menor: o modelo acerta com mais confiança. E liberar o modelo inteiro **piora** o aleatório (94,0% → 92,3%: 124 M de pesos sorteados para 1 045 mensagens decoram mais), enquanto **melhora** o pré-treinado (95,67% → 96,67%): os pesos da OpenAI começam num ponto em que pouca mudança basta, e o ajuste não tem por que se afastar dele.

**O que isso diz sobre "treinar do zero × adaptar"**, o objetivo da sprint. Em modelagem de língua, a diferença é enorme: a perda cai de 11,0 para 3,6 só por trocar os pesos ([Entregável 2](01-pesos-pre-treinados.md), P2), e nenhum treino possível sobre um conto chega perto disso. Numa tarefa estreita e cheia de pistas superficiais, como esta, um modelo treinado do zero chega a poucos pontos do adaptado, mas decorando mais e generalizando menos. O ganho do pré-treino cresce com o quanto a tarefa depende de entender a língua, e não só de reconhecer palavras. A A6 do Entregável 4 sugere onde: mensagens fora da distribuição do conjunto, que este experimento não mede.

**Cuidados.** Uma seed só por variante; com 300 mensagens de teste, diferenças de 1 a 2 pontos estão dentro do ruído. As acurácias por época na figura são de 5 lotes (40 mensagens, 2,5 pontos cada), e só servem para ver a tendência.

---

## 7. Usar o classificador

`classify_text(model, tokenizer, texto, max_length)` é o `classify_review` do livro: tokeniza, corta e completa a mensagem **exatamente como no treino** (mesmo `max_length`, mesmo padding), passa pelo modelo e devolve a classe e a probabilidade dela. As duas mensagens da p. 202 saem como no livro (L8):

| Mensagem | Livro | Projeto |
| -------- | ----- | ------- |
| "You are a winner you have been specially selected to receive $1000 cash or a $2000 award." | spam | spam (62,2%) |
| "Hey, just wanted to check if we're still on for dinner tonight? Let me know!" | not spam | not spam (98,0%) |

A confiança, que o livro não mostra, é informação: a mensagem de spam mais caricata do capítulo sai com só 62% — o modelo acerta, mas perto da fronteira. O [Entregável 4](03-avaliacao-classificacao.md) olha a confiança no teste inteiro.

Uma diferença deliberada para o livro: `classify_text` recusa um `max_length` maior que o contexto do modelo, em vez de recortá-lo em silêncio. A cabeça foi treinada lendo a posição `max_length − 1`, e recortar mudaria a posição lida sem aviso.

`save_classifier` grava o `state_dict` junto com a configuração do modelo, o número de classes e o `max_length` do treino, e `load_classifier` remonta tudo sem que quem chama precise saber a arquitetura — o mesmo princípio do `save_checkpoint` da Sprint 5. O `max_length` vai junto porque, sem ele, classificar uma mensagem nova com outro padding muda a posição lida e a decisão (A5 do Entregável 4).
