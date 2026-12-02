# Documentação técnica

Um diretório por sprint. Cada documento **interpreta** resultados — não repete código nem tabela.

A divisão entre as três pastas de escrita do projeto:

| Pasta            | Conteúdo                                              | Gerado por        |
| ---------------- | ----------------------------------------------------- | ----------------- |
| `docs/`          | Análise técnica: o que os números significam          | Escrito à mão     |
| `experimentos/`  | Configuração dos experimentos e resultados brutos     | Script            |
| `glossarios/`    | Glossário cumulativo e individual, um por integrante  | Escrito à mão     |

Regra prática: nada em `experimentos/resultados/` é editado à mão — se um número precisa mudar, muda-se o script e ele é executado de novo. `docs/` é o oposto: só texto autoral, citando os números de lá.

## Índice

**Visão do projeto inteiro:** [`relatorio-final.pdf`](relatorio-final.pdf), o relatório técnico final — objetivo, metodologia, o que cada sprint construiu, o modelo final, resultados consolidados e limitações.

### Sprint 2 — Capítulo 2: dados de texto

| Documento                                                | Cobre                                                                   |
| -------------------------------------------------------- | ----------------------------------------------------------------------- |
| [`sprint02/frente-a-analise.md`](sprint02/frente-a-analise.md) | Tokenização, vocabulário, Token IDs, comparativo com BPE. Questões 1 a 4 |
| [`sprint02/frente-b-analise.md`](sprint02/frente-b-analise.md) | Janela deslizante, DataLoader, embeddings, positional embeddings. Questões 5 a 10 |

Resultados correspondentes: [`experimentos/sprint02/resultados/frente-a.md`](../experimentos/sprint02/resultados/frente-a.md) e [`experimentos/sprint02/resultados/frente-b.md`](../experimentos/sprint02/resultados/frente-b.md).

### Sprint 3 — Capítulo 3: atenção

| Documento                                        | Cobre                                                                                   |
| ------------------------------------------------ | --------------------------------------------------------------------------------------- |
| [`sprint03/analise.md`](sprint03/analise.md)     | Self-attention, escala por √d_k, custo em d e T, atenção causal, dropout, multi-head, entrega para a Sprint 4 |

Resultados correspondentes: [`experimentos/sprint03/resultados/atencao.md`](../experimentos/sprint03/resultados/atencao.md).

### Sprint 4 — Capítulo 4: arquitetura GPT

Ponto de entrada: [`sprint04/README.md`](sprint04/README.md), com o mapa entregável → código → testes → experimentos.

| Documento                                                                    | Cobre                                                                                         |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`sprint04/01-transformer-block.md`](sprint04/01-transformer-block.md)       | Entregável 2: estrutura do bloco, função de cada componente, dimensões dos tensores            |
| [`sprint04/02-modelo-gpt.md`](sprint04/02-modelo-gpt.md)                     | Entregável 3: organização do GPTModel, caminho até os logits, parâmetros por componente        |
| [`sprint04/03-inferencia-e-geracao.md`](sprint04/03-inferencia-e-geracao.md) | Entregável 4: logits → probabilidades → token, laço autoregressivo, eval() e reprodutibilidade |
| [`sprint04/04-experimentos-e-analise.md`](sprint04/04-experimentos-e-analise.md) | Entregável 5: configuração, resultados e análise de cada experimento                        |

Resultados correspondentes: [`experimentos/sprint04/resultados/livro.md`](../experimentos/sprint04/resultados/livro.md) (exemplos do livro reproduzidos), [`arquitetura.md`](../experimentos/sprint04/resultados/arquitetura.md) e [`geracao.md`](../experimentos/sprint04/resultados/geracao.md).

### Sprint 5 — Capítulo 5: pré-treinamento

Ponto de entrada: [`sprint05/README.md`](sprint05/README.md), com o mapa entregável → código → testes → experimentos.

| Documento                                                                    | Cobre                                                                                         |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`sprint05/01-avaliacao-do-modelo.md`](sprint05/01-avaliacao-do-modelo.md)   | Entregável 2: cross-entropy, perplexidade, perdas de treino e validação, estado inicial e evolução |
| [`sprint05/02-treinamento.md`](sprint05/02-treinamento.md)                   | Entregável 3: laço de treino, AdamW, hiperparâmetros registrados, reprodução do livro          |
| [`sprint05/03-experimentos-de-treinamento.md`](sprint05/03-experimentos-de-treinamento.md) | Entregável 4: épocas, taxa de aprendizado, lote, regularização, sobreajuste, custo |
| [`sprint05/04-estrategias-de-geracao.md`](sprint05/04-estrategias-de-geracao.md) | Entregável 5: gulosa, amostragem, temperatura e top-k no modelo treinado; o que é efeito da estratégia e o que é efeito do treino |
| [`sprint05/05-salvamento-e-carregamento.md`](sprint05/05-salvamento-e-carregamento.md) | Entregável 6: o que vai no arquivo, ida e volta, o modelo carregado gerando texto, retomada do treino |

Resultados correspondentes: [`experimentos/sprint05/resultados/livro.md`](../experimentos/sprint05/resultados/livro.md) (exemplos do livro reproduzidos), [`avaliacao.md`](../experimentos/sprint05/resultados/avaliacao.md), [`treino.md`](../experimentos/sprint05/resultados/treino.md), [`geracao.md`](../experimentos/sprint05/resultados/geracao.md) e [`checkpoint.md`](../experimentos/sprint05/resultados/checkpoint.md).

### Sprint 6 — Seção 5.5 e capítulos 6 e 7: pesos pré-treinados e fine-tuning

Ponto de entrada: [`sprint06/README.md`](sprint06/README.md), com o mapa entregável → código → testes → experimentos.

| Documento                                                                    | Cobre                                                                                         |
| ---------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| [`sprint06/01-pesos-pre-treinados.md`](sprint06/01-pesos-pre-treinados.md)   | Entregável 2: formato e origem dos pesos, a tabela de correspondência OpenAI → GPTModel, pesos aleatórios × pré-treinados, erros de correspondência |
| [`sprint06/02-fine-tuning-classificacao.md`](sprint06/02-fine-tuning-classificacao.md) | Entregável 3: dados, padding, cabeça de classificação, congelamento, treino, camadas treináveis, posição lida, pré-treinado × aleatório |
| [`sprint06/03-avaliacao-classificacao.md`](sprint06/03-avaliacao-classificacao.md) | Entregável 4: antes × depois, precisão, revocação e F1, confiança, erros, proporção real de spam, padding na inferência |
| [`sprint06/04-fine-tuning-instrucoes.md`](sprint06/04-fine-tuning-instrucoes.md) | Entregável 5: formato Alpaca, padding por lote e −100, o treino e a régua do livro, antes × depois, máscara da instrução, avaliação de respostas livres |

Resultados correspondentes: [`experimentos/sprint06/resultados/livro.md`](../experimentos/sprint06/resultados/livro.md) (exemplos do livro reproduzidos), [`pesos.md`](../experimentos/sprint06/resultados/pesos.md), [`classificacao.md`](../experimentos/sprint06/resultados/classificacao.md), [`avaliacao.md`](../experimentos/sprint06/resultados/avaliacao.md), [`livro-instrucoes.md`](../experimentos/sprint06/resultados/livro-instrucoes.md) (exemplos do capítulo 7), [`instrucoes.md`](../experimentos/sprint06/resultados/instrucoes.md) e [`instrucoes-avaliacao.md`](../experimentos/sprint06/resultados/instrucoes-avaliacao.md); a demonstração do modelo final, em [`demo.md`](../experimentos/sprint06/resultados/demo.md).
