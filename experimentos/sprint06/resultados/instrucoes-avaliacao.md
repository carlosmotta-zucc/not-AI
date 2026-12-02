# Sprint 6 - Avaliação das respostas do fine-tuning por instruções (Entregável 5)

Gerado por `experimentos/sprint06/avaliacao_instrucoes.py`. Não editar à mão: rode o script novamente.

Fontes: `resultados/respostas-livro.json` (o modelo do livro, L14 de [`livro-instrucoes.md`](livro-instrucoes.md)) e `resultados/respostas-mascara.json` (o modelo com a máscara da instrução, I2 de [`instrucoes.md`](instrucoes.md)).

## I3 - Métricas locais das respostas do teste

**Pergunta:** quão perto as respostas geradas estão das respostas do dataset, medido sem nenhum outro modelo? E a máscara da instrução muda isso?

**Configuração:** cada resposta contra a do dataset, depois de normalizar (minúsculas, sem pontuação, sem artigos -- a normalização do SQuAD). Acerto exato: as duas iguais. Revocação: fração das palavras da referência presentes na resposta. Precisão: fração das palavras da resposta presentes na referência. F1: média harmônica das duas. ROUGE-L: a mesma conta sobre a maior subsequência comum, que respeita a ordem. Todas de 0 a 1, médias sobre as respostas. Implementação: `src/instruction/evaluation.py`.

| modelo          | respostas | acerto exato | precisão | revocação | F1    | ROUGE-L | contém a referência inteira | pararam no eos | palavras (resposta / referência) |
| --------------- | --------- | ------------ | -------- | --------- | ----- | ------- | --------------------------- | -------------- | -------------------------------- |
| modelo do livro | 110       | 15,5%        | 0.588    | 0.633     | 0.586 | 0.565   | 27 (25%)                    | 99%            | 8.6 / 7.4                        |
| com máscara     | 110       | 18,2%        | 0.583    | 0.615     | 0.587 | 0.563   | 26 (24%)                    | 100%           | 7.8 / 7.4                        |

**Par a par, no F1** (com máscara menos modelo do livro, nas mesmas 110 entradas): com máscara é melhor em 30, pior em 22 e empata em 58. Diferença média +0.001, intervalo de 95% por bootstrap pareado (10000 reamostragens, seed 42): [-0.033; +0.033]. O intervalo contém o zero: com 110 entradas, a diferença não se distingue do acaso.

**Distribuição do F1:**

| faixa de F1            | modelo do livro | com máscara |
| ---------------------- | --------------- | ----------- |
| [0; 0,2)               | 20              | 21          |
| [0,2; 0,4)             | 16              | 14          |
| [0,4; 0,6)             | 11              | 12          |
| [0,6; 0,8)             | 22              | 18          |
| [0,8; 1)               | 23              | 24          |
| 1 (exata nas palavras) | 18              | 21          |

![Distribuição do F1 das respostas do teste](figuras/instrucoes-f1.png)

Os valores da figura são os da tabela acima.

**As 8 respostas de menor F1 do modelo do livro:**

| #  | instrução / input                                                        | resposta do dataset                                                     | resposta do modelo                                                                    | F1   | revocação |
| -- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------- | ---- | --------- |
| 8  | Create a sentence using the word 'nostalgia'.                            | Nostalgia washed over her as she looked through the old photos.         | I was very nostalgic for my childhood.                                                | 0.00 | 0.00      |
| 26 | Translate 'Hello' into Russian.                                          | Привет (Privet)                                                         | The Russian translation of 'Hello' is 'Русский просторавляет' (Vyacheslav 'Boris' ... | 0.00 | 0.00      |
| 31 | Rewrite the following sentence to replace any cliché phrases. / It's ... | It's very easy.                                                         | .   A piece of cake is a cake.                                                        | 0.00 | 0.00      |
| 44 | Generate a sentence using the word 'transient.'                          | The transient nature of her visit left a lasting impression.            | She was transported from the park to the library.                                     | 0.00 | 0.00      |
| 47 | Categorize the following sentence as a statement, a question, or an ...  | Exclamation.                                                            | A statement.                                                                          | 0.00 | 0.00      |
| 49 | Find a synonym for the given verb. / Begin                               | Commence                                                                | Begin                                                                                 | 0.00 | 0.00      |
| 72 | Translate 'I am lost' into Italian.                                      | The Italian translation of 'I am lost' is 'Mi sono perso' (if male) ... | Il più più?                                                                           | 0.00 | 0.00      |
| 75 | Translate 'Can I have some water?' into French.                          | Puis-je avoir de l'eau?                                                 | Can I have some water?                                                                | 0.00 | 0.00      |

**Calibração com o livro:** as três respostas que o livro imprime (p. 235-236), medidas com as métricas daqui, ao lado da nota que o Llama 3 deu a cada uma (p. 244-245):

| resposta do dataset                                                        | resposta do livro                                                   | exata | revocação | F1   | ROUGE-L | nota do Llama 3 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------- | ----- | --------- | ---- | ------- | --------------- |
| The car is as fast as lightning.                                           | The car is as fast as a bullet.                                     | não   | 0.83      | 0.83 | 0.83    | 85              |
| The type of cloud typically associated with thunderstorms is cumulonimbus. | The type of cloud associated with thunderstorms is a cumulus cloud. | não   | 0.78      | 0.78 | 0.78    | 40              |
| Jane Austen.                                                               | The author of 'Pride and Prejudice' is Jane Austen.                 | não   | 1.00      | 0.40 | 0.40    | 95              |

A resposta da nuvem está errada (cumulus no lugar de cumulonimbus) e tem F1 0.78, perto do da resposta do carro (0.83), que está certa: as duas repetem quase toda a frase da referência, e o que decide é uma palavra só. A do Jane Austen está certa e tem o menor F1 (0.40), porque diz mais palavras do que a referência; a revocação (1.00) a reconhece, mas também dá 0.78 à da nuvem. O juiz por LLM separa as três (85, 40, 95); as métricas de palavras, não. Os números de I3 medem semelhança de palavras com a referência, não correção.

## I4 - O juiz do livro (outro LLM, pelo Ollama)

**Configuração:** o prompt da listing 7.11 (nota inteira de 0 a 100, com a resposta do dataset como referência), mandado ao modelo `llama3` do Ollama em `http://localhost:11434`, com seed 123, temperatura 0 e contexto de 2 048 tokens. O livro usa o Llama 3 de 8 B e obtém média 50.32 para o modelo dele (p. 246); a nota de outro juiz não é comparável a essa.

**Não executado:** o Ollama não respondeu em `http://localhost:11434`. Nesta máquina ele não está instalado: o Llama 3 de 8 B pede ~16 GB de RAM, e ela tem 15 GB. Para rodar onde houver Ollama: `ollama pull llama3` (ou `phi3`, ~8 GB) e `python experimentos/sprint06/avaliacao_instrucoes.py --juiz llama3`.

