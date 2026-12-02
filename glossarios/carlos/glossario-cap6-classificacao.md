# Glossário - Capítulo 6: Fine-Tuning for Classification
---

## 1. Fine-Tuning (ajuste fino)

Continuar o treino de um modelo que já foi pré-treinado, agora num conjunto menor e rotulado, para adaptá-lo a uma tarefa específica.

O pré-treino do capítulo 5 ensina o modelo a prever o próximo token em texto qualquer, e isso custa muito dado e muita computação. O fine-tuning aproveita esse ponto de partida em vez de começar de pesos aleatórios: o modelo já traz a estrutura da língua, e o treino novo só precisa orientá-lo para a tarefa. No livro, ele é o terceiro estágio da construção de um LLM, depois de implementar a arquitetura (capítulos 2 a 4) e pré-treinar (capítulo 5), e aparece de duas formas, que são as mais comuns: para classificação (este capítulo) e para seguir instruções (capítulo 7). O laço de treino é o mesmo do pré-treino; mudam os dados, a saída do modelo e o que se mede.

No capítulo, o ponto de partida é o GPT-2 small com os pesos da OpenAI carregados na seção 5.5, e o fine-tuning de 5 épocas leva 5.65 minutos num MacBook Air M3 (p. 197).

---

## 2. Classification Fine-Tuning (ajuste fino para classificação)

O fine-tuning em que o modelo aprende a escolher uma entre poucas classes fixas, em vez de gerar texto.

O modelo resultante é especializado: ele só sabe responder com as classes que viu no treino e não diz mais nada sobre o texto de entrada. Em troca, não precisa de instrução junto da entrada e pede menos dado e menos computação. O contraste é o instruction fine-tuning do capítulo 7, que treina o modelo para executar tarefas descritas em linguagem natural: mais versátil, mas mais caro em dados e em computação. O quadro "Choosing the right approach" (p. 171) resume a escolha: classificação para categorizar dados em classes predefinidas, como análise de sentimento ou detecção de spam; instruções para lidar com pedidos variados.

Na figura 6.3, o classificador de spam recebe "You are a winner you have been specially selected to receive $1000 cash or a $2000 award." sem nenhuma instrução e só pode responder "spam" ou "not spam".

---

## 3. Class Imbalance and Undersampling (desbalanceamento de classes e subamostragem)

O desbalanceamento é ter muito mais exemplos de uma classe do que de outra; a subamostragem corrige isso descartando exemplos da classe maior até as duas empatarem.

Com classes desbalanceadas, um modelo pode parecer bom só por apostar sempre na classe maior, e a acurácia deixa de dizer muita coisa. O livro escolhe subamostrar por simplicidade e para o treino ser curto, e avisa que há outros métodos (p. 174). O custo é jogar dado fora e treinar numa proporção que não é a do mundo real: o classificador passa a ver metade spam, enquanto num celular a proporção é bem menor.

O SMS Spam Collection tem 5 572 mensagens, 4 825 "ham" (não spam) e 747 "spam" (p. 173-174). Depois da subamostragem ficam 747 de cada, 1 494 no total; as 4 078 ham sorteadas para fora não entram em nenhum conjunto.

---

## 4. Test Set (conjunto de teste)

A parte dos dados que fica fora do treino e de todas as escolhas feitas durante ele, usada só no fim para medir o modelo.

O capítulo 5 tinha dois conjuntos, treino e validação. Aqui entra um terceiro porque a validação também acaba influenciando o modelo: é olhando para ela que se escolhem o número de épocas, a taxa de aprendizado e as camadas a treinar. Por isso o livro observa que a acurácia de validação costuma sair um pouco acima da de teste (p. 200): o modelo foi ajustado, indiretamente, para ir bem na validação. O teste é a única estimativa que nenhuma decisão de treino viu.

As 1 494 mensagens balanceadas são embaralhadas e divididas em 70% para treino, 10% para validação e 20% para teste: 1 045, 149 e 300 mensagens (p. 175).

---

## 5. Padding Token (token de preenchimento)

Um token sem conteúdo acrescentado ao fim das sequências mais curtas para que todas de um lote tenham o mesmo tamanho.

Um lote é um tensor retangular, mas as mensagens têm tamanhos diferentes. O livro considera duas saídas: cortar tudo no tamanho da menor mensagem, que é barato mas perde informação, ou completar tudo até a maior, que é o que ele faz (p. 175-176). O token usado é o <|endoftext|>, de ID 50256, que já existe no vocabulário do GPT-2. O padding vai até a maior mensagem do treino, e validação e teste são completados ou cortados nesse mesmo tamanho. Como o classificador lê a última posição, o tamanho do padding muda o que ele lê: o exercício 6.1, com padding até 1 024 tokens, derruba a acurácia de teste para 78.33% (apêndice C).

A maior mensagem do treino tem 120 tokens, então os lotes de treino têm shape (8, 120) e os rótulos, (8,) (p. 178-180). Com lotes de 8, saem 130 lotes de treino, 19 de validação e 38 de teste (p. 181).

---

## 6. Classification Head (cabeça de classificação)

A camada de saída nova que troca a de 50 257 saídas, uma por token do vocabulário, por uma com uma saída por classe.

É a única mudança de arquitetura do capítulo. O corpo do modelo continua produzindo um vetor de 768 números por posição, como no capítulo 4; antes esse vetor virava 50 257 logits, e agora vira 2. A camada nova é uma nn.Linear(768, 2) com pesos sorteados, já que não existe versão pré-treinada dela. O livro comenta que, sendo a tarefa binária, daria para usar uma saída só, mas isso exigiria trocar a função de perda; com duas saídas, a cross-entropy do capítulo 5 serve sem mudança (p. 184).

Com torch.manual_seed(123) antes da cabeça nova, a entrada "Do you have time" (IDs [5211, 345, 423, 640]) produz os logits [-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049] e [-3.5983, 3.9902], um par por posição (p. 188).

---

## 7. Frozen Layers (camadas congeladas)

Camadas cujos pesos ficam fixos durante o fine-tuning: o autograd não calcula gradiente para elas, e o otimizador não as muda.

No PyTorch, congelar é marcar requires_grad = False em cada parâmetro. O livro congela o modelo inteiro e depois libera a cabeça nova, a LayerNorm final e o último bloco transformer. O motivo vem do quadro "Fine-tuning selected layers vs. all layers" (p. 185): as camadas de baixo capturam estrutura básica da língua, útil em qualquer tarefa, e as de cima, padrões mais específicos; ajustar só o topo costuma bastar e sai mais barato. Treinar só a cabeça já funcionaria, mas o autor diz ter visto em experimentos que liberar mais camadas melhora a previsão. O exercício 6.2 libera o modelo inteiro e chega a 96.67% no teste, contra 95.67% do treino só no topo (apêndice C).

No projeto, o topo que treina tem 7 090 946 dos 124 441 346 pesos do classificador, 5.7%: os outros 11 blocos e as embeddings só fazem o forward.

---

## 8. Last Output Token (último token de saída)

A posição da sequência cujos logits viram a decisão da classe.

O modelo devolve um par de logits para cada posição de entrada, mas só um par vira a resposta. A escolha da última posição vem da máscara causal do capítulo 3: cada token só atende a si mesmo e aos anteriores, então só o último viu a mensagem inteira (figura 6.12, p. 189). Os logits das outras posições existem, mas a perda e a acurácia não os usam. O exercício 6.3 lê a primeira posição, que só viu o primeiro token, e a acurácia de teste cai para 75.00% (apêndice C). É também por isso que o padding importa: completar a mensagem desloca a última posição para cima de tokens de preenchimento.

Nos logits de "Do you have time" (verbete 6), o par usado é o da última linha, [-3.5983, 3.9902].

---

## 9. Logits to Class Label (dos logits ao rótulo)

A conversão dos dois logits da última posição numa classe, pelo índice do maior valor.

É a mesma operação da geração gulosa do capítulo 4, só que sobre 2 valores em vez de 50 257: o argmax devolve 0 ("not spam") ou 1 ("spam"). O softmax pode ser pulado, porque ele preserva a ordem dos valores, e o maior logit é sempre o de maior probabilidade (p. 191). Ele só é necessário quando se quer a probabilidade em si, por exemplo para saber o quanto o modelo está seguro.

Para os logits [-3.5983, 3.9902], o argmax dá 1: o modelo ainda sem ajuste chama "Do you have time" de spam (p. 192).

---

## 10. Classification Accuracy (acurácia de classificação)

A fração das mensagens cuja classe prevista é a correta.

É a métrica que o capítulo acompanha porque é a que interessa na tarefa, mas ela não é derivável: um peso que muda pouco não muda o argmax de nenhuma mensagem, e o gradiente seria zero. Por isso o treino minimiza a perda de classificação (verbete 11) e mede a acurácia à parte. A função calc_accuracy_loader do livro aplica o argmax na última posição de cada mensagem e conta os acertos. Com classes balanceadas, 50% é o acerto de quem chuta.

Antes do fine-tuning, sobre 10 lotes de cada conjunto, as acurácias são 46.25% (treino), 45.00% (validação) e 48.75% (teste) (p. 193). Depois, sobre os conjuntos inteiros, 97.21%, 97.32% e 95.67% (p. 200).

---

## 11. Classification Loss (perda de classificação)

A cross-entropy calculada só sobre os logits da última posição, contra o rótulo da mensagem.

No pré-treino, a perda era a média de uma classificação entre 50 257 tokens em cada posição do texto. Aqui é uma classificação entre 2 classes por mensagem: o calc_loss_batch do capítulo 6 pega logits[:, -1, :] e chama a mesma torch.nn.functional.cross_entropy. É ela que o otimizador minimiza, porque, ao contrário da acurácia, varia suavemente com os pesos. Uma perda alta com acurácia razoável indica um modelo que acerta, mas com pouca confiança.

Antes do fine-tuning, sobre 5 lotes, as perdas são 2.453 (treino), 2.583 (validação) e 2.322 (teste) (p. 194). No primeiro passo do treino elas valem 2.153 e 2.392, e no passo 600, o último registrado, 0.083 e 0.074 (p. 197).

---

## 12. Examples Seen (exemplos vistos)

A contagem de mensagens processadas pelo treino até um certo ponto, que substitui a contagem de tokens do capítulo 5.

No pré-treino, cada token é um exemplo de previsão, e contar tokens dava a medida de quanto o modelo tinha treinado. Na classificação, cada mensagem é uma decisão só, não importa quantos tokens tenha, e os tokens de padding não dizem nada sobre o treino. Por isso o train_classifier_simple guarda examples_seen, que cresce input_batch.shape[0] a cada passo. É uma das duas diferenças para o train_model_simple do capítulo 5; a outra é medir a acurácia no fim de cada época em vez de gerar uma amostra de texto (p. 195).

Em 5 épocas de 130 lotes de 8 mensagens, o treino do livro vê 5 200 exemplos: cada mensagem de treino passa 5 vezes pelo modelo.

---

## 13. Number of Epochs (número de épocas)

Quantas vezes o treino percorre o conjunto de treino inteiro; no fine-tuning, a principal alavanca contra o sobreajuste.

O conjunto de fine-tuning é pequeno, e passá-lo muitas vezes leva o modelo a decorar as mensagens em vez de aprender a tarefa. O quadro "Choosing the number of epochs" (p. 199) diz que não há receita universal: 5 é um bom ponto de partida; se a perda de validação subir depois das primeiras épocas, reduza; se a curva sugerir que ela ainda cairia, aumente. A leitura é a das curvas de treino e validação do capítulo 5, agora com a acurácia ao lado.

O livro mantém as 5 épocas porque a perda de validação acompanha a de treino até perto de 0 (figura 6.16, p. 198-199), e a diferença final entre treino (97.21%) e teste (95.67%) é pequena, sinal de pouco sobreajuste (p. 200).

---

## 14. Supervised Data (dados supervisionados)

Dados em que cada exemplo vem com a resposta certa, dada de fora do próprio texto.

No pré-treino, o rótulo de cada posição era o próximo token do mesmo texto, e ninguém precisava anotar nada. Aqui o rótulo, "ham" ou "spam", foi atribuído por pessoas a cada mensagem, e não dá para tirá-lo do texto. A seção 6.7 se chama justamente "Fine-tuning the model on supervised data". Antes de entrar no modelo, o rótulo vira número: "ham" é 0 e "spam" é 1 (p. 174), o mesmo índice da saída correspondente na cabeça de classificação.

Cada linha do SMS Spam Collection é um par (rótulo, texto), separados por tabulação.

---

## 15. Classifying New Text (classificar um texto novo)

Usar o modelo ajustado numa mensagem que não está em nenhum dos conjuntos, repetindo nela o preparo do treino.

A função classify_review do livro tokeniza o texto, corta-o no tamanho máximo do treino e o completa com padding até esse mesmo tamanho, roda o modelo em modo de avaliação e aplica o argmax na última posição. O padding precisa ser o do treino: a última posição só tem o significado que o modelo aprendeu se cair no mesmo lugar em que caía nas mensagens de treino. Para usar o modelo numa sessão nova, o livro salva o state_dict, como no capítulo 5.

As duas mensagens da seção 6.8 (p. 201-202): "You are a winner you have been specially selected to receive $1000 cash or a $2000 award." sai "spam", e "Hey, just wanted to check if we're still on for dinner tonight? Let me know!" sai "not spam".
