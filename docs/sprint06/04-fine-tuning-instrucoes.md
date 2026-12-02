# Entregável 5 — Fine-tuning para seguir instruções

**Da classe fixa à resposta livre.** O classificador do [Entregável 3](02-fine-tuning-classificacao.md) escolhe entre duas respostas possíveis. O fine-tuning do capítulo 7 ensina o modelo a receber um pedido em linguagem natural — "passe esta frase para a voz passiva", "qual a capital da Dinamarca?" — e escrever a resposta. Nada na arquitetura muda: a cabeça continua a de 50 257 saídas, a perda continua a do próximo token, e o laço é o do pré-treino da Sprint 5. O que muda é o dado: pares instrução–resposta num formato fixo. Este documento cobre a preparação desses dados em [`src/instruction/data.py`](../../src/instruction/data.py), o treino em [`trainer.py`](../../src/instruction/trainer.py), as respostas e a avaliação delas em [`responses.py`](../../src/instruction/responses.py) e [`evaluation.py`](../../src/instruction/evaluation.py), e os experimentos sobre o efeito do ajuste e da máscara da instrução. Os números vêm de [`livro-instrucoes.md`](../../experimentos/sprint06/resultados/livro-instrucoes.md) (L9 a L14), [`instrucoes.md`](../../experimentos/sprint06/resultados/instrucoes.md) (I1 e I2) e [`instrucoes-avaliacao.md`](../../experimentos/sprint06/resultados/instrucoes-avaliacao.md) (I3 e I4).

---

## 1. Classificação × instruções

| | Classificação (capítulo 6) | Instruções (capítulo 7) |
| - | -------------------------- | ----------------------- |
| Dado | mensagem + rótulo | instrução (+ entrada opcional) + resposta |
| Modelo de partida | GPT-2 small (124 M) | GPT-2 medium (355 M): o small tem capacidade de menos para seguir instruções (p. 226) |
| Saída | cabeça trocada: `Linear(768 → 2)` | a mesma cabeça do pré-treino, `Linear(1 024 → 50 257)` |
| Treináveis | último bloco, norma final e cabeça (5,7%) | todos os 406 M de pesos |
| Perda | cross-entropy numa posição só, contra a classe | cross-entropy do próximo token em todas as posições válidas |
| Avaliação | acurácia, precisão, revocação, F1 | comparar texto livre com uma referência — o difícil do capítulo |

O fine-tuning para classificação especializa o modelo numa decisão; o por instruções mantém o modelo gerando texto e muda **o que** ele gera depois de um pedido. Por isso a avaliação deixa de ser uma contagem de acertos (seção 7).

---

## 2. O conjunto de instruções e o formato Alpaca

O `instruction-data.json` do livro tem 1 100 entradas, cada uma com `instruction`, `input` e `output`. `load_instruction_data` o baixa de um commit fixo do repositório do livro e confere o SHA-256, a mesma prática do `src/corpus.py` e do SMS Spam Collection. A divisão é a do livro, 85% / 10% / 5% sem embaralhar: **935 entradas de treino, 55 de validação e 110 de teste** (L9).

Cada entrada vira texto no estilo Alpaca (`format_input` e `format_response`):

```
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Convert the active sentence to passive: 'The chef cooks the meal every day.'

### Response:
The meal is cooked every day by the chef.
```

A seção `### Input:` só aparece quando a entrada tem `input`, e 775 das 1 100 (70%) não têm. O formato não é decoração: é ele que diz ao modelo onde termina o pedido e onde começa a resposta, e o mesmo texto fixo aparece em todas as entradas. Os números mostram o quanto: formatado, cada exemplo tem de 40 a 91 tokens (média 56,4), e **a resposta é só 32% deles**. O preâmbulo e o cabeçalho `### Instruction:`, iguais em todas as entradas, somam 24 tokens. A seção 6 volta a isso.

---

## 3. Os lotes: padding por lote e o −100

`instruction_collate` é a `custom_collate_fn` do livro, e faz três coisas com as entradas de um lote:

1. **Completa até a maior entrada do lote**, com o `<|endoftext|>` (50 256), e não até a maior do conjunto, como no capítulo 6. Os lotes de treino têm comprimento T entre 57 e 91 tokens (média 70,1). Completar tudo até 91 daria 84 448 posições por época em vez de 65 080: 30% a mais de conta para os mesmos alvos.
2. **Desloca os alvos em uma posição**, como no pré-treino: em cada posição, o alvo é o token seguinte.
3. **Troca por −100 os alvos de padding, menos o primeiro `<|endoftext|>`.** O `F.cross_entropy` do PyTorch ignora alvos −100 (é o `ignore_index` padrão), então o padding não entra na perda nem no gradiente. O primeiro `<|endoftext|>` fica, de propósito: é com ele que o modelo aprende a **parar** depois da resposta.

O exemplo de brinquedo do livro confere número a número (L10): a perda de dois alvos é 1,1269, a de três é 0,7936, e a de três com o último em −100 volta a 1,1269. Nos dados do capítulo, 52 335 das 65 080 posições de uma época (80,4%) são alvos que contam. Os lotes de treino com seed 123 têm os mesmos shapes impressos nas p. 225–226 ((8, 61), (8, 76), (8, 73), …), o que só acontece se o padding for por lote e o embaralhamento for o do livro (L11). São 116 lotes de treino por época, 7 de validação e 14 de teste.

O efeito do primeiro `<|endoftext|>` aparece no fim: **109 das 110 respostas do teste terminam sozinhas**, sem chegar ao limite de 256 tokens (L14).

---

## 4. O modelo e o treino

**O modelo de partida.** `load_pretrained_gpt2("gpt2-medium")`, o carregador do [Entregável 2](01-pesos-pre-treinados.md), com o mesmo código do small: 24 blocos, `emb_dim` 1 024, 16 cabeças. São 406 286 336 parâmetros (355 M e a cópia da tabela de tokens na cabeça). Antes de qualquer ajuste, diante da primeira instrução da validação, ele escreve exatamente o que o livro imprime na p. 229 (L12):

> `### Response: The chef cooks the meal every day. ### Instruction: Convert the active sentence to passive: 'The chef cooks the`

Ele **reconhece o padrão do texto** — cria a seção de resposta e depois outra instrução —, mas não segue o pedido: repete a frase original. É o mesmo diagnóstico do capítulo 6 com a pergunta "é spam?": o pré-treino ensina a continuar texto, não a obedecer.

**O treino.** Nenhuma camada é congelada e a cabeça não muda. `finetune_instruction` chama o `train_model` da Sprint 5 sem alterar o laço: AdamW com lr 5·10⁻⁵ e weight decay 0,1, 2 épocas (232 passos), lotes de 8, seed 123, avaliação a cada 5 passos sobre 5 lotes e uma amostra gulosa no fim de cada época.

**A única mudança na Sprint 5: a régua da avaliação.** O `loader_loss` da Sprint 5 pondera cada lote pelo número de alvos (`targets.numel()`), o que conta também as posições −100 e dá mais peso aos lotes longos. O `calc_loss_loader` do livro faz a média simples das perdas dos lotes. No pré-treino as duas coincidem, porque todos os lotes têm o mesmo tamanho; aqui, não. Sobre os mesmos 5 lotes, a régua da Sprint 5 dá 3,8235 de perda inicial de treino, e o livro imprime 3,8259. Por isso o `train_model` ganhou um parâmetro `evaluator`: o laço é o mesmo, e só a régua das avaliações muda. O padrão continua a régua da Sprint 5, então nenhum número das sprints anteriores muda (a suíte inteira continua passando). Com a régua do livro, as perdas iniciais batem até a 5ª casa (3,825896 contra 3,825909 no treino), e a diferença de ~10⁻⁵ é o arredondamento do float32 em outro hardware.

**A reprodução do livro (L13).** O livro treinou numa GPU A100; o projeto, em CPU. As perdas do passo 0 são idênticas. Depois, as diferenças aparecem na 3ª casa: até 0,001 nos passos 5 a 15, até 0,006 nas linhas impressas da época 2, e 0,012 no passo 115, o maior desvio. Pelo critério do projeto (meia unidade na 3ª casa), 9 das 10 linhas do log "não conferem", e o relatório publica o desvio de cada uma. Não é outra trajetória: a mesma conta, em outro hardware, acumula diferenças de arredondamento a cada passo, como a Sprint 5 já tinha visto ao comparar CPU e GPU. A prova de que o treino é o mesmo está no texto: **as amostras das duas épocas e as três respostas de teste impressas no livro saem idênticas** (L13 e L14). No total, 26 das 35 comparações conferem, e as 9 restantes são essas linhas do log.

![Perdas do fine-tuning por instruções](../../experimentos/sprint06/resultados/figuras/livro-instrucoes-perdas.png)

**Leitura das curvas.** A perda cai de 2,64 para menos de 1,0 nos primeiros 10 passos: o modelo aprende o formato quase de imediato. Depois, a validação desce devagar até ~0,66 no fim da primeira época e praticamente para ali (0,63 a 0,69 na segunda), enquanto o treino segue caindo até 0,29. A distância entre as duas cresce de 0,18 no passo 100 para 0,36 no fim: a segunda época serve mais para ajustar o conjunto de treino do que para generalizar — o mesmo formato da figura 7.17 do livro.

**Custo.** 24,5 min de treino em CPU (12 min por época, dos quais 8,5 min em avaliações e amostras) e 5,8 min para gerar as 110 respostas (3,2 s cada). O livro cita 0,87 min numa A100 e 15,78 min na CPU de um MacBook Air M3. O passo mais pesado é a memória: o fine-tuning completo do medium reserva ~11,5 GB (pesos, gradientes e os dois momentos do AdamW, mais as ativações). Numa máquina de 16 GB, roda com o arquivo de paginação do Windows no automático.

---

## 5. Antes × depois do fine-tuning (I1)

Nas 110 entradas de teste, com duas réguas: a do livro (todos os alvos válidos, prompt e resposta) e só a resposta (os alvos do prompt também em −100):

| Modelo | Perda no teste (régua do livro) | Perda só na resposta | Perplexidade na resposta |
| ------ | ------------------------------- | -------------------- | ------------------------ |
| sem ajuste | 3,841 | 2,427 | 11,3 |
| ajustado | 0,685 | 0,807 | 2,2 |

As duas réguas contam histórias diferentes, e as duas são verdadeiras. Na do livro, a perda cai 5,6 vezes; mas parte disso é o modelo ter decorado o **formato**: o preâmbulo e os cabeçalhos são o mesmo texto em todas as entradas, e depois do ajuste prevê-los quase não custa. Antes do ajuste, o prompt era a parte mais difícil (a perda total, 3,84, fica acima da da resposta, 2,43); depois, vira a mais fácil (0,69 contra 0,81). A medida honesta de "responder melhor" é a da resposta: **a perplexidade cai de 11,3 para 2,2**. O modelo sem ajuste hesitava, em média, entre 11 tokens a cada passo da resposta certa; o ajustado, entre 2.

Quatro das cinco primeiras respostas do teste mostram a mudança de comportamento:

| Instrução | Sem ajuste | Ajustado |
| --------- | ---------- | -------- |
| Rewrite the sentence using a simile: *The car is very fast.* | `### Output: The car is very slow. ### Instruction: ...` | The car is as fast as a bullet. |
| Name the author of 'Pride and Prejudice'. | `### Name: ### Title: ### Author: ### Title: ...` | The author of 'Pride and Prejudice' is Jane Austen. |
| What is the periodic symbol for chlorine? | The periodic symbol for chlorine is a circle with a white circle around it. ... | The periodic symbol for chlorine is CH3. |
| Correct the punctuation in the sentence: *Its time to go home.* | `### Output: I'm going to go home. ### Instruction: ...` | It's time to go home. |

Antes, nenhuma das cinco termina antes de 64 tokens: o modelo inventa cabeçalhos e continua escrevendo. Depois, responde no formato e para. O cloro mostra o limite do que o ajuste faz: a resposta tem a forma perfeita e o conteúdo errado (o símbolo é Cl). **935 exemplos ensinam o comportamento — onde começar, como formular, quando parar —; o conhecimento vem do pré-treino**, e onde o GPT-2 medium não sabe, o modelo ajustado responde com confiança uma coisa errada.

---

## 6. A máscara da instrução (I2, exercício 7.2)

O livro calcula a perda sobre todos os alvos válidos, inclusive os do prompt, e deixa como exercício a alternativa: mascarar a instrução, trocando por −100 os alvos que são tokens do prompt, para a perda cobrir só a resposta. `create_instruction_loaders(..., mask_prompt=True)` faz isso, e o experimento repete o treino do livro (mesmos lotes, mesma ordem, mesma seed) mudando só os alvos.

O efeito no sinal de treino é grande: numa época, a perda passa a ser calculada sobre 17 754 alvos (27,5% das posições) em vez de 52 335 (80,4%). Cada passo é orientado por um terço dos alvos de antes — a resposta, o cabeçalho `### Response:` e o `<|endoftext|>`.

| Modelo | Perda no teste (régua do livro) | Perda só na resposta | Acerto exato | F1 de palavras | Pararam sozinhas |
| ------ | ------------------------------- | -------------------- | ------------ | -------------- | ---------------- |
| ajustado (livro) | 0,685 | 0,807 | 15,5% | 0,586 | 99% |
| ajustado com máscara | 3,035 | **0,775** | 18,2% | 0,587 | 100% |

- **Na régua do livro, a máscara "piora" (3,035)**, mas por construção: o modelo com máscara nunca foi treinado para prever o prompt, e essa régua o cobra por isso.
- **Na resposta, que é o que interessa, a máscara melhora um pouco**: perda 0,775 contra 0,807, a mesma perplexidade (2,2).
- **Nas respostas geradas, não há diferença mensurável.** O acerto exato sobe de 17 para 20 respostas, e o F1 médio fica igual. Comparando par a par as 110 respostas, a máscara é melhor em 30, pior em 22 e empata em 58; o intervalo de 95% da diferença no F1 (bootstrap pareado) vai de −0,033 a +0,033 e contém o zero.
- **A validação com máscara mostra mais cedo o ajuste ao treino**: chega a 0,690 no passo 125 e sobe para 0,70–0,75 enquanto o treino cai a 0,16. Com todo o gradiente concentrado nas respostas, a segunda época as decora mais depressa.

O livro cita um trabalho (Shi et al., 2024) em que treinar também sobre a instrução ajudou (p. 223). Aqui, com 935 exemplos e 2 épocas, nem uma escolha nem a outra se distingue do acaso nas respostas: a máscara troca um sinal mais amplo por um mais focado, e os dois chegam ao mesmo lugar.

---

## 7. Avaliar respostas livres (I3 e I4)

Um classificador acerta ou erra. Uma resposta livre pode estar certa com outras palavras ("as fast as a bullet" quando a referência diz "as fast as lightning"), ou errada com quase as mesmas palavras. O livro resolve isso com outro LLM como juiz (o Llama 3 de 8 B, pelo Ollama); o projeto mede primeiro com métricas que não dependem de outro modelo, em `evaluation.py`: depois de normalizar o texto (minúsculas, sem pontuação e sem artigos, a normalização do SQuAD), **acerto exato**, **F1 de palavras** (a média harmônica entre a fração das palavras da resposta que estão na referência e a fração das da referência que estão na resposta) e **ROUGE-L** (a mesma conta sobre a maior subsequência comum, que respeita a ordem).

| Modelo | Acerto exato | Precisão | Revocação | F1 | ROUGE-L | Contém a referência inteira | Palavras (resposta / referência) |
| ------ | ------------ | -------- | --------- | -- | ------- | --------------------------- | -------------------------------- |
| ajustado (livro) | 15,5% | 0,588 | 0,633 | 0,586 | 0,565 | 25% | 8,6 / 7,4 |

![Distribuição do F1 das respostas](../../experimentos/sprint06/resultados/figuras/instrucoes-f1.png)

A distribuição é bimodal: 41 respostas com F1 a partir de 0,8 (18 iguais nas palavras) e 20 abaixo de 0,2. O meio da escala é ambíguo, e as piores respostas mostram por quê:

- **Traduções** para russo, italiano e francês: o GPT-2 foi treinado quase só em inglês, e responde com palavras inventadas ("Il più più?") ou devolve a frase em inglês. São erros de verdade.
- **Frases criativas** ("crie uma frase com a palavra *nostalgia*"): "I was very nostalgic for my childhood." é uma resposta válida, com F1 0 porque não repete as palavras da referência. Aqui a métrica erra.
- **Sinônimos e categorias**: "Begin" como sinônimo de *begin*, "A statement" para uma exclamação. Erros de verdade.

**O que as métricas de palavras medem.** O livro imprime três respostas do seu modelo, que o projeto reproduz, e a nota que o Llama 3 deu a cada uma (p. 244–245):

| Referência | Resposta | F1 | Nota do Llama 3 |
| ---------- | -------- | -- | --------------- |
| The car is as fast as lightning. | The car is as fast as a bullet. (certa) | 0,83 | 85 |
| ... thunderstorms is cumulonimbus. | ... thunderstorms is a cumulus cloud. (errada) | 0,78 | 40 |
| Jane Austen. | The author of 'Pride and Prejudice' is Jane Austen. (certa) | 0,40 | 95 |

A resposta errada da nuvem tem F1 quase igual ao da certa do carro, porque as duas repetem quase toda a frase da referência e o que decide é uma palavra só. A do Jane Austen está certa e tem o menor F1, porque diz mais do que a referência. O juiz separa as três; as métricas de palavras, não. O mesmo vale para o cloro da seção 5: "CH3" no lugar de "Cl" tem F1 0,83. **O F1 de 0,59 mede o quanto as respostas se parecem com as do dataset, não o quanto estão certas.** O que as métricas medem com segurança é o comportamento: 99% das respostas param sozinhas, e têm o tamanho das de referência (8,6 palavras contra 7,4).

**O juiz do livro (I4) não foi executado.** O código está pronto (`query_ollama`, `judge_responses`, com o prompt da listing 7.11) e detecta o Ollama sozinho, mas o Llama 3 de 8 B pede ~16 GB de RAM, e a máquina de referência tem 15,7. Para rodar onde houver: `ollama pull llama3` e `python experimentos/sprint06/avaliacao_instrucoes.py --juiz llama3`. A média do livro para o modelo dele é 50,32 (p. 246); a nota de outro juiz não seria comparável a essa.

---

## 8. Resumo

| Pergunta | Resposta |
| -------- | -------- |
| O que muda em relação ao capítulo 6? | Só os dados e o formato: a arquitetura, a cabeça, a perda e o laço são os do pré-treino. Todos os pesos treinam. |
| O projeto reproduz o capítulo 7? | Dados, formato, lotes, máscara de padding, perdas iniciais (até a 5ª casa), amostras e as três respostas impressas: sim. O log de treino difere na 3ª casa (até 0,012), CPU contra a A100 do livro. 26 de 35 comparações. |
| O que o fine-tuning ensinou? | O comportamento: o modelo sem ajuste inventa cabeçalhos e não para; o ajustado responde no formato e para sozinho em 99% dos casos. Na resposta, a perplexidade cai de 11,3 para 2,2. |
| E o conteúdo? | Vem do pré-treino. Onde o GPT-2 medium não sabe (símbolos químicos, traduções), a resposta tem a forma certa e o conteúdo errado. |
| A máscara da instrução ajuda? | Na perda da resposta, um pouco (0,775 contra 0,807); nas respostas geradas, não se distingue do acaso com 110 entradas. |
| Como se avalia? | Acerto exato 15,5%, F1 0,59, ROUGE-L 0,57 — semelhança com a referência, não correção. O juiz por LLM do livro mede melhor, e fica pronto para rodar onde houver memória. |
