# Glossário — Capítulo 6: Fine-Tuning for Classification

João Antônio Sarturi Popp — Inteligência Artificial e Sistemas Inteligentes — UNOESC

---

## 1. Fine-Tuning (no cap. 6)

**Equivalente:** Ajuste fino.

**Definição:** Já tinha aparecido no cap. 1 como o segundo estágio: continuar treinando o modelo pré-treinado num dataset menor e rotulado, de uma tarefa específica. Aqui ele vira código. É o estágio 3 da figura 6.1, que tem dois caminhos: fine-tuning pra classificação (passo 8, este capítulo) e fine-tuning pra seguir instruções (passo 9). O livro diz que essas são as duas formas mais comuns de fazer fine-tuning de modelo de linguagem.

**Função:** Adaptar o modelo que o pré-treino deixou bom em completar texto a uma tarefa-alvo; no capítulo, classificar SMS como "spam" ou "not spam". Junta o que veio antes: a arquitetura do cap. 4 e os pesos da OpenAI carregados no fim do cap. 5.

**Relação:** O loop de treino é o mesmo do pré-treino (a figura 6.15 repete os 8 passos da 5.11), com o mesmo AdamW, e o resumo do capítulo frisa que a função de perda continua sendo a cross entropy. A entrada também continua sendo texto convertido em token IDs. O que muda é o dado (texto + rótulo de classe), a camada de saída (termo 10) e a forma de acompanhar o treino: acurácia (termo 14) em vez de um texto de amostra.

**Exemplo:** Os 10 passos da figura 6.4, em 3 estágios. Preparar o dataset: (1) baixar, (2) pré-processar, (3) criar os data loaders. Preparar o modelo: (4) inicializar, (5) carregar os pesos pré-treinados, (6) modificar pro fine-tuning, (7) implementar as funções de avaliação. Ajustar e usar: (8) fazer o fine-tuning, (9) avaliar o modelo ajustado, (10) usar em dado novo.

---

## 2. Classification Fine-Tuning

**Equivalente:** Ajuste fino para classificação.

**Definição:** Fine-tuning em que o modelo é treinado pra reconhecer um conjunto fixo de rótulos de classe, como "spam" e "not spam". Em vez de prever o próximo token, como no pré-treino, ele passa a devolver o rótulo certo do texto.

**Função:** Gera um modelo altamente especializado. O ponto-chave do livro é que ele fica restrito às classes que viu no treino: diz se a mensagem é spam ou não e mais nada sobre o texto (figura 6.3). Também não precisa de instrução junto da entrada; recebe só a mensagem.

**Relação:** A seção 6.1 compara com o instruction fine-tuning, que treina o modelo num conjunto de tarefas descritas por instruções em linguagem natural (figura 6.2: responder "yes" ou "no" se um texto é spam, ou traduzir uma frase pro alemão). O quadro "Choosing the right approach" resume a troca: instruction é mais versátil, mas pede datasets maiores e mais computação; classification pede menos dado e menos computação, mas só serve pras classes treinadas. O livro acrescenta que, em geral, é mais fácil desenvolver um modelo especialista do que um generalista que vá bem em várias tarefas. Na arquitetura, a mudança é trocar a camada de saída por uma cabeça de classificação (termo 10).

**Exemplo:** Fora de LLM, o livro cita identificar espécies de plantas em imagens, separar notícias em esporte, política e tecnologia, e distinguir tumores benignos de malignos. No capítulo: "You are a winner you have been specially selected to receive $1000 cash or a $2000 award." → spam; "Hey, just wanted to check if we're still on for dinner tonight? Let me know!" → not spam.

---

## 3. Balanced Dataset e Undersampling

**Equivalente:** Dataset balanceado e subamostragem.

**Definição:** O dataset do capítulo é o SMS Spam Collection, da UCI: 5.572 mensagens de texto salvas num `.tsv` com as colunas `Label` e `Text`. Ele é desbalanceado, com 4.825 "ham" (não spam) e 747 "spam". Undersampling é sortear da classe maior só a quantidade da menor e descartar o resto; o resultado é um dataset balanceado.

**Função:** O livro balanceia por simplicidade e porque prefere um dataset pequeno, que deixa o fine-tuning mais rápido. A `create_balanced_dataset` (listagem 6.2) sorteia 747 "ham" com `sample(num_spam, random_state=123)` e junta com os 747 "spam".

**Relação:** Depois os rótulos em texto viram inteiros com `map({"ham": 0, "spam": 1})`. O livro compara com converter texto em token IDs, só que com 2 IDs em vez de um vocabulário de mais de 50.000 palavras. Ele avisa que existem outros métodos pra lidar com classes desbalanceadas, fora do escopo do livro (apêndice B).

**Exemplo:** `df["Label"].value_counts()` dá `ham 4825` e `spam 747` antes, e `ham 747` e `spam 747` depois do `create_balanced_dataset`.

---

## 4. Evaluation Dataset

**Equivalente:** Conjunto de avaliação (no capítulo, a validação e o teste; o livro chama de *evaluation subsets*, subconjuntos de avaliação).

**Definição:** A parte dos dados que fica fora do treino e serve pra medir o modelo. A `random_split` (listagem 6.3) embaralha o dataset balanceado inteiro com `df.sample(frac=1, random_state=123)` e corta em 70% treino, 10% validação e 20% teste; o livro diz que essas proporções são comuns em machine learning pra treinar, ajustar e avaliar modelos.

**Função:** A validação acompanha o treino (losses e acurácias a cada avaliação) e orienta decisões como o número de épocas; o teste dá o número final, com mensagens que o modelo nunca viu. O livro comenta que a acurácia de validação costuma sair um pouco acima da de teste, porque o desenvolvimento do modelo ajusta hiperparâmetros olhando a validação, e isso pode não generalizar tão bem pro teste.

**Relação:** É o training set e o validation set do cap. 5 com um terceiro conjunto. Os três viram CSV (`train.csv`, `validation.csv` e `test.csv`) pra reaproveitar depois.

**Exemplo:** Com lotes de 8, o livro imprime 130 batches de treino, 19 de validação e 38 de teste (termo 7). Depois do fine-tuning, a acurácia é 97,21% no treino, 97,32% na validação e 95,67% no teste.

---

## 5. Padding Token (no cap. 6)

**Equivalente:** Token de preenchimento.

**Definição:** Token acrescentado no fim das sequências mais curtas pra todas ficarem do mesmo tamanho e caberem num tensor de batch. No cap. 2 eu tinha anotado que o `<|endoftext|>` podia ser reaproveitado como padding; aqui isso acontece: o token de padding é o `<|endoftext|>`, ID 50256.

**Função:** As mensagens têm tamanhos diferentes, e o livro dá duas opções pra montar os batches: truncar todas no tamanho da mais curta, que é mais barato mas pode perder muita informação, ou completar todas até o tamanho da mais longa, que preserva o conteúdo inteiro. Ele escolhe completar.

**Relação:** Em vez de colar a string `"<|endoftext|>"` no texto, o 50256 vai direto na lista de token IDs (figura 6.6). Pra conferir o ID, `tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})` devolve `[50256]`. O tamanho alvo é o da maior mensagem do treino, 120 tokens, e validação e teste são completados ou truncados nesse mesmo tamanho. O teto é o contexto do modelo, 1.024.

**Exemplo:** Figura 6.6: "This is the first text message" vira `[1212, 318, 262, 717, 2420, 3275]`; completada até a mais longa do exemplo (11 tokens), ganha cinco 50256 no fim. Exercício 6.1: completar até 1.024 em vez de 120. Pelo apêndice C, a acurácia de teste cai pra 78,33% (contra 95,67%).

---

## 6. SpamDataset

**Equivalente:** N/A — nome próprio (classe do livro; em português, "dataset de spam").

**Definição:** A classe `Dataset` do capítulo (listagem 6.4). No `__init__`, lê o CSV, tokeniza todas as mensagens de uma vez (pré-tokeniza), acha o tamanho da maior com `_longest_encoded_length` quando `max_length` é `None`, trunca as que passam de `max_length` e completa as menores com 50256. O `__getitem__` devolve o par (token IDs, rótulo), os dois como tensor `long`.

**Função:** Garantir que todos os exemplos tenham o mesmo tamanho, que é a condição pro `DataLoader` empilhar vários num batch (termo 7).

**Relação:** Nos capítulos anteriores, os batches saíam da janela deslizante, que já cortava o texto em pedaços do mesmo tamanho; aqui cada mensagem é um exemplo, com o tamanho dela, por isso o padding. O dataset de treino define o `max_length`, e os de validação e teste recebem `max_length=train_dataset.max_length`.

**Exemplo:** `train_dataset.max_length` dá 120: a maior mensagem do treino tem 120 tokens, que o livro chama de tamanho comum pra SMS.

---

## 7. Training Batch

**Equivalente:** Lote de treinamento.

**Definição:** O grupo de exemplos que o modelo processa de uma vez e que gera uma atualização de pesos. No capítulo, cada batch tem 8 mensagens de 120 token IDs e um vetor com os 8 rótulos (figura 6.7).

**Função:** Agrupar em batches deixa o treino mais eficiente, o mesmo motivo dos batches de pedaços de texto dos capítulos anteriores. A diferença é o alvo: cada linha agora tem um rótulo de classe (0 ou 1), e não os próximos tokens.

**Relação:** Os data loaders (listagem 6.5) usam `batch_size=8` e `num_workers=0`, que o livro diz ser compatível com a maioria dos computadores. O de treino tem `shuffle=True` e `drop_last=True`; os de validação e teste não embaralham e não descartam o último batch incompleto, como já era no cap. 5. Depende do `SpamDataset` (termo 6) ter deixado todos os exemplos do mesmo tamanho.

**Exemplo:** O último batch do loader de treino tem entradas `torch.Size([8, 120])` e rótulos `torch.Size([8])`. São 130 batches de treino, 19 de validação e 38 de teste.

---

## 8. Pretrained Weights (no cap. 6)

**Equivalente:** Pesos pré-treinados.

**Definição:** Os pesos do GPT-2 da OpenAI, carregados com o mesmo `download_and_load_gpt2` e o mesmo `load_weights_into_gpt` do fim do cap. 5. O resumo do capítulo diz que, antes do fine-tuning, o modelo pré-treinado é carregado como modelo base.

**Função:** São o ponto de partida do classificador, os passos 4 e 5 da figura 6.4 (listagem 6.6). O capítulo usa o `"gpt2-small (124M)"`.

**Relação:** O `BASE_CONFIG` tem `vocab_size` 50.257, `context_length` 1.024, `"drop_rate": 0.0` e `"qkv_bias": True`, com o `model_configs` dando `emb_dim`, `n_layers` e `n_heads` de cada tamanho. O dropout em 0 já tinha aparecido no cap. 5, onde o livro anota que é possível e comum usar dropout 0. Antes de mexer no modelo, o livro faz dois testes: gera texto pra confirmar que os pesos entraram certo, e tenta fazer o modelo classificar spam só com uma instrução no prompt. No segundo o modelo não consegue, e o livro diz que é o esperado, porque ele só passou por pré-treino e não por instruction fine-tuning.

**Exemplo:** `generate_text_simple` com 15 tokens novos a partir de "Every effort moves you": "Every effort moves you forward. The first step is to understand the importance of your work". No teste com o prompt "Is the following text 'spam'? Answer with 'yes' or 'no': ...", o modelo só repete a pergunta.

---

## 9. Transfer Learning

**Equivalente:** Aprendizado por transferência.

**Definição:** Reaproveitar o que um modelo aprendeu numa tarefa como ponto de partida de outra. O livro não usa esse nome; a ideia aparece no esquema de dois estágios do cap. 1 (pré-treino em texto sem rótulo, depois fine-tuning num dataset rotulado menor, figura 1.3) e no quadro "Fine-tuning selected layers vs. all layers" da seção 6.5.

**Função:** Explica por que o fine-tuning funciona com pouco dado. Pelo quadro da 6.5, as camadas mais baixas de um modelo de linguagem capturam estruturas básicas da língua e semântica que servem pra muitas tarefas e datasets, enquanto as últimas, perto da saída, ficam com padrões mais finos e específicos da tarefa. Por isso, ajustar só as últimas costuma bastar pra adaptar o modelo a uma tarefa nova.

**Relação:** Os pesos pré-treinados (termo 8) são o que é transferido; o congelamento (termo 11) preserva a parte geral e deixa ajustar só a parte específica. O mesmo quadro diz que ajustar só um número pequeno de camadas é mais eficiente computacionalmente.

**Exemplo:** No capítulo, os embeddings e os 11 primeiros transformer blocks ficam com os pesos da OpenAI sem mudar; só o último block, a `final_norm` e a cabeça nova são ajustados, e o classificador chega a 95,67% de acurácia no teste depois de 5 épocas.

---

## 10. Classification Head

**Equivalente:** Cabeça de classificação (no código, a nova `model.out_head`).

**Definição:** A camada de saída nova que substitui a `out_head` original. A original projetava os 768 valores escondidos no vocabulário inteiro, 50.257 saídas; a nova projeta em 2 saídas, uma pra cada classe: 0 ("not spam") e 1 ("spam"), como na figura 6.9.

**Função:** É a única mudança de arquitetura que transforma o modelo de linguagem em classificador; o resto do `GPTModel` fica igual. Com ela, cada token de entrada passa a gerar 2 logits, um por classe, em vez de 50.257.

**Relação:** O livro comenta que, por a tarefa ser binária, daria pra usar um nó de saída só, mas aí teria que mudar a função de perda; ele prefere a abordagem geral de um nó por classe (3 nós pra separar notícias em "Technology", "Sports" e "Politics", por exemplo). O código usa `BASE_CONFIG["emb_dim"]` em vez de 768 fixo, pra servir também nos GPT-2 maiores. A cabeça nova nasce com `requires_grad=True`, então é treinável mesmo com o resto congelado (termo 11).

**Exemplo:** `torch.manual_seed(123)`, `num_classes = 2` e `model.out_head = torch.nn.Linear(in_features=BASE_CONFIG["emb_dim"], out_features=num_classes)`. Pra "Do you have time" (`[5211, 345, 423, 640]`), a saída que seria `[1, 4, 50257]` vira `torch.Size([1, 4, 2])`.

---

## 11. Frozen Layers

**Equivalente:** Camadas congeladas (o livro usa o verbo *freeze*, congelar, e chama essas camadas de *nontrainable*, não treináveis).

**Definição:** Camadas cujos parâmetros não mudam durante o treino. Congelar o modelo é pôr `requires_grad = False` em todos os parâmetros.

**Função:** Escolher o que o fine-tuning pode alterar. O livro congela tudo e depois libera o último transformer block e a `final_norm`, que liga esse block à saída; a cabeça nova já é treinável (figura 6.10). Os outros 11 blocks e as camadas de embedding ficam congelados. Pelo quadro da 6.5, como o modelo é pré-treinado, não é preciso ajustar todas as camadas, e ajustar poucas ainda é mais barato.

**Relação:** Tecnicamente, treinar só a cabeça já bastaria, mas o autor diz que, nos experimentos dele, liberar mais camadas melhora visivelmente o desempenho (detalhes no apêndice B). É a aplicação prática do transfer learning (termo 9). Exercício 6.2: o contrário, não congelar nada e ajustar o modelo inteiro; pelo apêndice C, o teste sobe 1 ponto, de 95,67% pra 96,67%.

**Exemplo:** `for param in model.parameters(): param.requires_grad = False`; depois `for param in model.trf_blocks[-1].parameters(): param.requires_grad = True` e o mesmo pra `model.final_norm.parameters()`.

---

## 12. Trainable Parameters

**Equivalente:** Parâmetros treináveis.

**Definição:** Os parâmetros com `requires_grad=True`: os que o treino atualiza.

**Função:** Definem o tamanho real do ajuste. No capítulo, são a cabeça de classificação, o último transformer block e a `final_norm`; o resto do modelo continua com os pesos da OpenAI. O livro aponta como efeito colateral bom que ajustar poucas camadas é mais eficiente computacionalmente.

**Relação:** São o complemento das camadas congeladas (termo 11). No exercício 6.2, com o modelo inteiro treinável, o teste vai a 96,67% (apêndice C).

**Exemplo:** Logo depois de trocar a cabeça, o livro observa que a `out_head` nova tem `requires_grad=True` por padrão e que, naquele momento, ela é a única camada que seria atualizada no treino; em seguida ele libera também o último block e a `final_norm` (figura 6.10).

---

## 13. Last Output Token

**Equivalente:** Último token de saída.

**Definição:** A última linha da saída do modelo, `outputs[:, -1, :]`. O modelo continua devolvendo um vetor por token de entrada (agora com 2 valores), mas o fine-tuning usa só o do último.

**Função:** É dele que sai a classe da mensagem inteira: na loss, na acurácia (termo 14) e no `classify_review` (termo 17).

**Relação:** O motivo é a máscara de atenção causal do cap. 3: cada token só enxerga a si mesmo e os anteriores, então o último é o único com acesso a todos e acumula mais informação (figura 6.12, em que "time" é o único com pontuação de atenção pra todos os tokens). É a mesma linha que o `generate_text_simple` do cap. 4 usava pra escolher o próximo token. Exercício 6.3: usar o primeiro token (`[:, 0, :]`) no lugar do último; pelo apêndice C, o teste cai pra 75,00%, já que o primeiro token tem menos informação.

**Exemplo:** Pra "Do you have time", a saída `[1, 4, 2]` é `[[-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049], [-3.5983, 3.9902]]`, e o último token é `[-3.5983, 3.9902]`.

---

## 14. Classification Accuracy

**Equivalente:** Acurácia de classificação.

**Definição:** A fração, ou porcentagem, de previsões corretas num conjunto de dados:

$$
\text{acurácia} = \frac{\text{previsões corretas}}{\text{total de exemplos}}
$$

A previsão de cada mensagem é o `argmax` dos 2 logits do último token.

**Função:** É a métrica que avalia o classificador, no lugar do texto de amostra do pré-treino. A `calc_accuracy_loader` (listagem 6.8) roda o modelo em `eval()` e sem gradiente, soma os acertos com `(predicted_labels == target_batch).sum().item()` e divide pelo número de exemplos; o `num_batches` deixa estimar com poucos batches.

**Relação:** A previsão segue o mesmo caminho que escolhia o próximo token nos capítulos anteriores (softmax e depois `argmax`), só que com 2 saídas em vez de 50.257; o livro diz que o softmax é opcional, porque o maior logit já corresponde à maior probabilidade. Como a acurácia não é diferenciável, o livro usa a cross entropy como substituta (*proxy*) pra maximizá-la: a `calc_loss_batch` é a do cap. 5 com um ajuste, a loss é calculada só no último token, `model(input_batch)[:, -1, :]`, contra o rótulo.

**Exemplo:** Antes do fine-tuning, estimando com 10 batches: treino 46,25%, validação 45,00% e teste 48,75%, perto do chute de 50%. Losses iniciais, com 5 batches: 2,453, 2,583 e 2,322. Depois do fine-tuning, nos conjuntos inteiros: treino 97,21%, validação 97,32% e teste 95,67%.

---

## 15. Precision, Recall e F1-score

**Equivalente:** Precisão, revocação (ou sensibilidade) e medida F1.

**Definição:** Observação minha: o livro não usa essas métricas; entram aqui porque o enunciado da Sprint 6 (Entregável 4) cita precisão, revocação e F1 pra avaliar o classificador. Com "spam" como classe positiva: VP são os spams marcados como spam, FP os "ham" marcados como spam e FN os spams que passaram como "ham".

$$
\text{precisão} = \frac{VP}{VP + FP} \qquad \text{revocação} = \frac{VP}{VP + FN} \qquad F_1 = \frac{2 \cdot \text{precisão} \cdot \text{revocação}}{\text{precisão} + \text{revocação}}
$$

**Função:** Separam os dois erros que a acurácia mistura. A precisão responde "das que eu marquei como spam, quantas eram?" (um FP é mensagem legítima barrada); a revocação, "dos spams que existiam, quantos eu peguei?" (um FN é spam que chegou na caixa). O F1 é a média harmônica dos dois.

**Relação:** Saem da mesma passada da `calc_accuracy_loader` (termo 14), contando VP, FP e FN em vez de só os acertos. No teste balanceado a acurácia já diz bastante; num dataset desbalanceado como o original (4.825 "ham" contra 747 "spam", termo 3), ela pode enganar, e aí precisão e revocação mostram o que ela esconde.

**Exemplo:** Exemplo inventado, não é resultado do livro: num teste com 150 spams e 150 "ham", se o modelo marca 140 mensagens como spam e 135 delas são spam, então VP = 135, FP = 5 e FN = 15. Precisão = 135 ÷ 140 ≈ 96,4%, revocação = 135 ÷ 150 = 90,0% e F1 ≈ 93,1%; a acurácia seria (135 + 145) ÷ 300 ≈ 93,3%.

---

## 16. train_classifier_simple

**Equivalente:** N/A — nome próprio (função do livro; em português, "treinar classificador simples").

**Definição:** A função de fine-tuning (listagem 6.10), praticamente a `train_model_simple` do cap. 5. O livro aponta só duas diferenças: conta os exemplos vistos (`examples_seen`) em vez de tokens, e calcula a acurácia de treino e de validação no fim de cada época em vez de imprimir um texto de amostra.

**Função:** Executa o passo 8 da figura 6.4 (seção 6.7, "Fine-tuning the model on supervised data"). Pra cada batch, as mesmas três linhas de sempre: `optimizer.zero_grad()`, `loss.backward()` e `optimizer.step()`, com a loss do último token. A cada `eval_freq` passos chama a `evaluate_model`, idêntica à do cap. 5, e no fim devolve as listas de losses e acurácias e o `examples_seen`.

**Relação:** O otimizador é o AdamW do cap. 5, agora com `lr=5e-5` (no pré-treino era 0,0004) e `weight_decay=0.1`. Sobre o número de épocas, o livro diz que não tem receita universal e que 5 costuma ser um bom começo: se aparecer overfitting cedo, diminui; se a validação ainda estiver caindo, aumenta. Os gráficos saem da `plot_values`, que põe um segundo eixo x com os exemplos vistos.

**Exemplo:** `num_epochs = 5`, `eval_freq=50` e `eval_iter=5`: uns 6 minutos num MacBook Air M3 (5,65 min no log) e menos de meio minuto numa V100 ou A100. A primeira avaliação dá `Ep 1 (Step 000000): Train loss 2.153, Val loss 2.392` e a última, `Ep 5 (Step 000600): Train loss 0.083, Val loss 0.074`. A acurácia estimada com 5 batches vai de 70,00% / 72,50% (treino / validação) na época 1 a 100,00% / 97,50% nas épocas 4 e 5. As curvas de treino e validação ficam juntas (figuras 6.16 e 6.17), sem sinal claro de overfitting.

---

## 17. classify_review

**Equivalente:** N/A — nome próprio (função do livro; em português, "classificar avaliação").

**Definição:** A função que usa o classificador num texto novo (listagem 6.12, passo 10 da figura 6.4). Repete o pré-processamento do `SpamDataset`: tokeniza, trunca, completa com 50256 até `max_length` e acrescenta a dimensão de batch. Depois roda o modelo em `eval()` e sem gradiente, pega os logits do último token e devolve "spam" se o `argmax` der 1 e "not spam" se der 0.

**Função:** É o produto final do capítulo: entra uma mensagem, sai a classe. Recebe o mesmo `max_length` do treino (`train_dataset.max_length`), pra mensagem chegar no mesmo formato que o modelo viu no fine-tuning.

**Relação:** Junta os termos 5, 13 e 14. Depois o modelo é salvo com `torch.save(model.state_dict(), "review_classifier.pth")`, como no cap. 5, pra ser reaproveitado sem treinar de novo.

**Exemplo:** As duas mensagens do termo 2: a do prêmio de US$ 1.000 sai "spam" e a do jantar sai "not spam", as duas certas.