# not-AI — Construindo um LLM do zero

Projeto transversal (Projeto LLM) da disciplina **Inteligência Artificial e Sistemas Inteligentes** — Engenharia de Computação, UNOESC Joaçaba, 2026/2. Prof. Kleyton Hoffmann.

O objetivo é construir, de forma incremental ao longo do semestre, um modelo de linguagem completo **do zero**, seguindo o livro _Build a Large Language Model (From Scratch)_, de Sebastian Raschka.

Não é objetivo competir com modelos comerciais. O modelo é pequeno o suficiente para rodar no hardware disponível. O que se busca aqui é compreensão arquitetural, implementação autoral, experimentação e análise.

O [relatório técnico final](docs/relatorio-final.pdf) (PDF) resume o projeto inteiro: o que foi construído em cada etapa, os principais resultados e as limitações.

## O modelo final

**Um assistente que segue instruções em inglês, construído sobre um GPT implementado do zero.** A arquitetura — tokenização, embeddings, atenção causal multi-cabeça, blocos Transformer, o `GPTModel` e o laço de treino — é a do projeto, escrita nas Sprints 2 a 5. Nela foram carregados os pesos pré-treinados do GPT-2 medium (355 M de parâmetros, publicados pela OpenAI), e o modelo foi ajustado por instruções com 935 pares instrução–resposta (capítulo 7). Ele recebe um pedido em linguagem natural e escreve a resposta.

A mesma base mostra as outras duas capacidades que o semestre construiu: gerar texto e, adaptada por fine-tuning de classificação, detectar spam.

| Capacidade | Modelo | O que faz | Resultado |
| ---------- | ------ | --------- | --------- |
| **Seguir instruções** (o modelo final) | GPT-2 medium na arquitetura do projeto, ajustado por instruções | recebe uma instrução (e uma entrada opcional) e escreve a resposta | para sozinho no fim da resposta em 109 de 110 casos; perplexidade na resposta de 11,3 → 2,2; 15,5% de respostas exatas ([Entregável 5](docs/sprint06/04-fine-tuning-instrucoes.md)) |
| Classificar mensagens | GPT-2 small, cabeça de 2 classes, último bloco ajustado | diz se um SMS é spam ou não, com a confiança | 95,67% de acerto no teste, F1 0,956 ([Entregáveis 3 e 4](docs/sprint06/02-fine-tuning-classificacao.md)) |
| Gerar texto | o `GPTModel` treinado do zero (Sprint 5) ou com os pesos do GPT-2 (Sprint 6) | continua um texto, token a token | do zero, aprende e depois decora o conto de treino; com os pesos do GPT-2, escreve inglês fluente ([Sprint 5](docs/sprint05/README.md), [Entregável 2](docs/sprint06/01-pesos-pre-treinados.md)) |

Respostas reais do modelo final (conjunto de teste, entradas que o treino não viu):

| Instrução | Resposta do modelo |
| --------- | ------------------ |
| What is the capital of Denmark? | The capital of Denmark is Copenhagen. |
| Rewrite the sentence using a simile: *The car is very fast.* | The car is as fast as a bullet. |
| Name the author of 'Pride and Prejudice'. | The author of 'Pride and Prejudice' is Jane Austen. |
| What is the periodic symbol for chlorine? | The periodic symbol for chlorine is CH3. ✗ |

O último exemplo mostra o limite: o ajuste ensina o **comportamento** — responder no formato e parar —, e o **conhecimento** vem do pré-treino do GPT-2 medium. Onde ele não sabe, a resposta tem a forma certa e o conteúdo errado. O modelo só funciona bem em inglês e em pedidos curtos.

Para usar (depois de gerar os modelos com os scripts da Sprint 6, que gravam os arquivos em `checkpoints/`):

```python
from src.classification import classify_text, load_classifier
from src.instruction import generate_response, load_instruction_model
from src.tokenizer import BPETokenizer

tokenizer = BPETokenizer()
assistente = load_instruction_model("checkpoints/sprint06-instrucoes-gpt2-medium.pth")
generate_response(assistente.model, tokenizer, {"instruction": "What is the capital of Denmark?", "input": ""}).text
# -> 'The capital of Denmark is Copenhagen.'

classificador = load_classifier("checkpoints/sprint06-classificador-spam.pth")
classify_text(classificador.model, tokenizer, "Can you pick up some milk on your way home?", classificador.max_length)
# -> ('not spam', 0.99...)
```

Os dois arquivos não são versionados (1,6 GB e 0,5 GB): `python experimentos/sprint06/rodar_instrucoes.py` grava o assistente (~1 h em CPU) e `python experimentos/sprint06/livro_exemplos.py` grava o classificador (~12 min).

Para ver o modelo final atravessando o pipeline inteiro — tokens, Token IDs, os shapes em cada componente, a escolha do próximo token, as respostas e a classificação —, rode `python demo.py`. A saída da última execução está em [`experimentos/sprint06/resultados/demo.md`](experimentos/sprint06/resultados/demo.md), para ler sem rodar nada.

## Pipeline

```
Texto
  -> Tokenização
  -> Token IDs
  -> Embeddings
  -> Positional Embeddings
  -> Multi-Head Attention
  -> Transformer Blocks
  -> GPT
  -> Treinamento
  -> Geração de Texto
  -> Pesos pré-treinados (GPT-2 da OpenAI)
  -> Fine-tuning: classificação e instruções
```

Cada etapa do pipeline corresponde a uma sprint. O que é implementado em uma sprint é reaproveitado nas seguintes — daí o código reutilizável viver em `src/`, e não dentro dos notebooks.

## Integrantes

| Integrante   | Pasta do glossário   |
| ------------ | -------------------- |
| Carlos Motta | `glossarios/carlos/` |
| João Popp    | `glossarios/joao/`   |

## Estado atual

| Sprint   | Capítulo   | Conteúdo                                                    | Status                        |
| -------- | ---------- | ----------------------------------------------------------- | ----------------------------- |
| Sprint 0 | Preparação | Ambiente, Git, PyTorch, estrutura do repositório            | Concluído                     |
| Sprint 1 | Cap. 1     | Introdução a LLMs, glossário, Quiz 1, mapa conceitual GPT   | Glossário do Carlos/João concluído |
| Sprint 2 | Cap. 2     | Tokenização, embeddings, positional embeddings, DataLoader  | Concluída                     |
| Sprint 3 | Cap. 3     | Self-Attention, Causal Attention, Multi-Head Attention      | Concluída                 |
| Sprint 4 | Cap. 4     | Arquitetura GPT, Transformer Block, LayerNorm, FFN, geração | Concluída                  |
| Sprint 5 | Cap. 5     | Treinamento, função de perda, otimizadores, avaliação       | Concluída                     |
| Sprint 6 | Cap. 5.5, 6 e 7 | Pesos pré-treinados, fine-tuning, integração, apresentação | Concluída |

Ciclo de cada sprint: **Leitura → Glossário → Quiz → Implementação → Experimentação → Análise**.

A Sprint 2 foi dividida em duas frentes:

| Frente | Escopo                                                                 | Entregas                                                                                                                                                    |
| ------ | ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A      | Do texto ao Token ID: tokenização, vocabulário, comparativo com o BPE   | [`src/tokenizer/`](src/tokenizer/), [`tests/test_tokenizer.py`](tests/test_tokenizer.py), [análise](docs/sprint02/frente-a-analise.md) |
| B      | Do Token ID ao lote: janela deslizante, DataLoader, embeddings, positional embeddings | [`src/dataset/`](src/dataset/), [`src/embeddings/`](src/embeddings/), [`notebooks/sprint02/`](notebooks/sprint02/), [`tests/test_dataset.py`](tests/test_dataset.py), [`tests/test_embeddings.py`](tests/test_embeddings.py), [análise](docs/sprint02/frente-b-analise.md) |

## Estrutura do repositório

```
.
├── README.md               # este arquivo
├── requirements.txt        # dependências (mantido sempre atualizado)
├── check_environment.py    # verificação do ambiente (Sprint 0)
├── demo.py                 # demonstração do modelo final, de ponta a ponta (Sprint 6)
├── src/                    # implementações reutilizáveis entre sprints
│   ├── corpus.py           # download e cache dos corpora
│   ├── tokenizer/          # Sprint 2 — texto → tokens → Token IDs
│   ├── dataset/            # Sprint 2 — Token IDs → pares (entrada, alvo) → lotes
│   ├── embeddings/         # Sprint 2 — Token IDs → vetores
│   ├── attention/          # Sprint 3 — vetores → vetores de contexto
│   ├── transformer/        # Sprint 4 — LayerNorm, GELU, FeedForward, TransformerBlock
│   ├── model/              # Sprint 4 — GPTConfig e GPTModel: Token IDs → logits
│   ├── generation/         # Sprint 4 — logits → próximo token; geração autoregressiva
│   ├── training/           # Sprint 5 — perda, perplexidade, laço de treino, TrainingConfig, checkpoints
│   ├── pretrained/         # Sprint 6 — pesos do GPT-2 da OpenAI: download, safetensors, correspondência de nomes
│   ├── classification/     # Sprint 6 — fine-tuning para classificação (spam): dados, cabeça, congelamento, métricas
│   └── instruction/        # Sprint 6 — fine-tuning por instruções (capítulo 7)
├── tests/                  # testes das implementações de src/ e checkpoints do livro
├── notebooks/              # exploração e pipeline ponta a ponta, um diretório por sprint
│   ├── sprint02/
│   ├── sprint03/
│   └── sprint04/
├── experimentos/           # scripts de experimento e resultados, um diretório por sprint
│   ├── sprint02/
│   │   └── resultados/     # tabelas geradas pelos scripts — não editar à mão
│   ├── sprint03/
│   │   └── resultados/     # tabelas e figuras geradas — não editar à mão
│   │       └── figuras/
│   ├── sprint04/
│   │   └── resultados/     # tabelas e figuras geradas — não editar à mão
│   │       └── figuras/
│   ├── sprint05/
│   │   └── resultados/     # tabelas e figuras geradas — não editar à mão
│   │       └── figuras/
│   └── sprint06/
│       └── resultados/     # tabelas e figuras geradas — não editar à mão
│           └── figuras/
├── docs/                   # análise técnica de cada sprint
│   ├── sprint02/
│   ├── sprint03/
│   ├── sprint04/           # um documento por entregável; README.md é o ponto de entrada
│   ├── sprint05/           # idem
│   └── sprint06/           # idem
├── glossarios/             # glossário cumulativo, um diretório por integrante
│   ├── carlos/
│   └── joao/
├── checkpoints/            # modelos treinados e pesos do GPT-2 (não versionados, baixados ou gerados pelos scripts)
└── data/                   # corpora (não versionados, baixados sob demanda)
```

Diretórios ainda não criados aparecem acima porque definem o destino do código que virá.

A divisão entre `experimentos/` e `docs/` é deliberada: `experimentos/` guarda o script e a tabela que ele gera, `docs/` guarda a interpretação. Resultado sem interpretação não conta como análise — ver [docs/README.md](docs/README.md).

## Como rodar

Requer **Python 3.11+**.

```bash
# clonar
git clone <url-do-repositorio>
cd not-AI

# ambiente virtual
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# dependências
pip install -r requirements.txt

# notebooks
jupyter notebook
```

Para verificar se o PyTorch enxerga a GPU (opcional — o projeto roda em CPU):

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Verificação completa do ambiente:

```bash
python check_environment.py
```

Demonstração do modelo final (precisa dos modelos ajustados da Sprint 6 em `checkpoints/`; o script diz como gravá-los se faltarem):

```bash
python demo.py
python demo.py --instrucao "What is the plural of 'mouse'?"
python demo.py --mensagem "You won a free cruise! Reply YES to claim."
```

### Testes e experimentos

```bash
# testes das implementações de src/ (não requerem pytest)
python tests/test_tokenizer.py
python tests/test_dataset.py
python tests/test_embeddings.py
python tests/test_self_attention.py
python tests/test_causal_attention.py
python tests/test_multi_head_attention.py
python tests/test_attention_pipeline.py
python tests/test_transformer_components.py
python tests/test_transformer_block.py
python tests/test_gpt_model.py
python tests/test_generation.py
python tests/test_gpt_pipeline.py
python tests/test_book_checkpoints.py      # monta o GPT de 124M (~650 MB de RAM)
python tests/test_training.py
python tests/test_checkpoint.py
python tests/test_book_checkpoints_ch5.py  # treina o GPT de 124M por 6 passos (~3 GB de RAM, ~30 s)
python tests/test_pretrained.py
python tests/test_classification.py
python tests/test_book_checkpoints_ch6.py  # baixa o GPT-2 small (523 MB) na 1ª vez; ~1 min depois disso
python tests/test_instruction.py
python tests/test_book_checkpoints_ch7.py  # baixa o GPT-2 medium (1,4 GB) e o dataset na 1ª vez; ~1 min depois disso

# experimentos da Sprint 2 — regeneram experimentos/sprint02/resultados/
python experimentos/sprint02/frente_a_experimentos.py
python experimentos/sprint02/frente_b_experimentos.py

# experimentos da Sprint 3 — regeneram experimentos/sprint03/resultados/ e as figuras
python experimentos/sprint03/atencao_experimentos.py

# experimentos da Sprint 4 — regeneram experimentos/sprint04/resultados/ e as figuras
python experimentos/sprint04/livro_exemplos.py
python experimentos/sprint04/arquitetura_experimentos.py
python experimentos/sprint04/geracao_experimentos.py

# experimentos da Sprint 5 — regeneram experimentos/sprint05/resultados/ e as figuras
python experimentos/sprint05/livro_exemplos.py          # treina o GPT de 124M do livro (~4 min)
python experimentos/sprint05/avaliacao_experimentos.py  # ~2 min
python experimentos/sprint05/treino_experimentos.py     # ~22 min
python experimentos/sprint05/geracao_experimentos.py    # ~14 min
python experimentos/sprint05/checkpoint_experimentos.py # ~6 min; grava checkpoints/sprint05-base-10-epocas.pth

# experimentos da Sprint 6 — regeneram experimentos/sprint06/resultados/ e as figuras
python experimentos/sprint06/livro_exemplos.py           # ~12 min; grava checkpoints/sprint06-classificador-spam.pth
python experimentos/sprint06/pesos_experimentos.py       # ~9 min; baixa o GPT-2 medium (1,4 GB) na 1ª vez
python experimentos/sprint06/classificacao_experimentos.py  # ~1h30
python experimentos/sprint06/avaliacao_experimentos.py   # ~15 min; usa o classificador do livro_exemplos
python experimentos/sprint06/rodar_instrucoes.py         # ~1 h, reserva ~11,5 GB de RAM; fine-tuning por instruções (os três scripts do E5)
```

Os corpora são baixados para `data/` e os pesos do GPT-2 para `checkpoints/gpt2/` na primeira execução, com tamanho e SHA-256 conferidos; nada precisa ser obtido à mão.

## Convenções

Resumo abaixo. O detalhamento completo, incluindo instruções voltadas a assistentes de IA, vive em `CLAUDE.md` — arquivo local, fora do controle de versão (`.gitignore`), então não chega em quem clona o repositório; as convenções que valem para qualquer colaborador estão resumidas aqui.

- **Implementação autoral.** Nada de cópia integral do livro ou de repositórios públicos: nomes de variáveis, estrutura e comentários são próprios.
- **Sem atalhos prontos.** `nn.MultiheadAttention`, `nn.Transformer` e equivalentes não substituem os componentes que a sprint pede para implementar — entram só como _baseline_ de comparação em experimentos.
- **Código em inglês, comentários e docstrings em português.** Toda função pública documenta o _shape_ de entrada e saída.
- **Comentar o porquê, não o quê.**
- **Seeds fixas** em qualquer experimento com aleatoriedade, para reprodutibilidade.
- **Hiperparâmetros centralizados** em dicionário de configuração ou `config.py`, nunca espalhados como números mágicos.
- **Um commit por etapa significativa.**

## Glossário

O glossário é cumulativo, individual e vale nota. Ele não é uma tradução de termos: registra o **significado** e a **função** de cada conceito dentro do modelo de linguagem.

Cada entrada traz definição, função no modelo, relação com outros conceitos e um exemplo — conceitual, matemático ou computacional.

| Capítulo | Carlos                                                    | João                                              |
| -------- | --------------------------------------------------------- | -------------------------------------------------- |
| 1        | [glossário](glossarios/carlos/glossario-cap1-llm.md)      | [glossário](glossarios/joao/Glossario-cap01.md)    |
| 2        | [glossário](glossarios/carlos/glossario-cap2-dados-texto.md) | [glossário](glossarios/joao/Glossario-cap02.md)    |
| 3        | [glossário](glossarios/carlos/glossario-cap3-atencao.md)  | [glossário](glossarios/joao/Glossario_cap03.md)    |
| 4        | [glossário](glossarios/carlos/glossario-cap4-gpt.md)      | [glossário](glossarios/joao/Glossario_cap04.md)    |
| 5        | [glossário](glossarios/carlos/glossario-cap5-pretreinamento.md) | [glossário](glossarios/joao/Glossario_cap05.md)    |
| 6        | [glossário](glossarios/carlos/glossario-cap6-classificacao.md) | [glossário](glossarios/joao/Glossario_cap06.md)    |
| 7        | —                                                         | [glossário](glossarios/joao/Glossario_cap07.md)    |

## Experimentos

Todo componente implementado tem um experimento associado, variando parâmetros, configuração ou dados, e observando o impacto sobre comportamento, desempenho ou custo computacional.

Cada experimento registra:

1. Hipótese ou pergunta
2. Configuração testada (valores exatos)
3. Resultado (números, gráficos)
4. Interpretação técnica, relacionada ao conceito estudado

Resultado sem interpretação não conta como análise. Por isso os itens 1 a 3 ficam em `experimentos/` (script e tabela gerada) e o item 4 em `docs/` (texto autoral, citando aqueles números).

A partir da Sprint 4, os exemplos do livro também viram experimento: [`experimentos/sprint04/livro_exemplos.py`](experimentos/sprint04/livro_exemplos.py) refaz cada exemplo do capítulo com o código de `src/` e publica o valor do livro ao lado do obtido, e [`tests/test_book_checkpoints.py`](tests/test_book_checkpoints.py) afirma que os dois coincidem. Na Sprint 5, o mesmo vale para a avaliação e o treino ([`experimentos/sprint05/livro_exemplos.py`](experimentos/sprint05/livro_exemplos.py) e [`tests/test_book_checkpoints_ch5.py`](tests/test_book_checkpoints_ch5.py)): o treino de 10 épocas do capítulo é refeito em CPU e reproduz o log e as amostras de texto impressos. Na Sprint 6, [`experimentos/sprint06/livro_exemplos.py`](experimentos/sprint06/livro_exemplos.py) e [`tests/test_book_checkpoints_ch6.py`](tests/test_book_checkpoints_ch6.py) fazem o mesmo com os pesos da OpenAI (seção 5.5) e o fine-tuning para classificação (capítulo 6): o texto gerado com os pesos carregados, o log do fine-tuning e as acurácias finais saem iguais aos do livro. Para o capítulo 7, [`experimentos/sprint06/livro_instrucoes.py`](experimentos/sprint06/livro_instrucoes.py) e [`tests/test_book_checkpoints_ch7.py`](tests/test_book_checkpoints_ch7.py) conferem os dados, os lotes, as perdas iniciais e as respostas impressas; o log do fine-tuning difere do livro na 3ª casa, porque o livro treinou numa GPU e o projeto em CPU. Os valores impressos no livro ficam num lugar só, [`tests/book_reference.py`](tests/book_reference.py), com a página de cada um.

Análises publicadas:

| Sprint | Documento                                                            | Cobre                                                              |
| ------ | -------------------------------------------------------------------- | ------------------------------------------------------------------ |
| 2      | [Frente A](docs/sprint02/frente-a-analise.md)                        | Tokenização, vocabulário, Token IDs, comparativo com o BPE          |
| 2      | [Frente B](docs/sprint02/frente-b-analise.md)                        | Janela deslizante, DataLoader, embeddings, positional embeddings    |
| 3      | [Análise](docs/sprint03/analise.md)                                  | Self-attention, escala, atenção causal, dropout, multi-head          |
| 4      | [Visão geral](docs/sprint04/README.md)                               | Mapa das entregas, configuração base, principais resultados          |
| 4      | [Transformer Block](docs/sprint04/01-transformer-block.md)           | Estrutura do bloco, função de cada componente, dimensões             |
| 4      | [Modelo GPT](docs/sprint04/02-modelo-gpt.md)                         | Organização do GPTModel, logits, parâmetros por componente           |
| 4      | [Inferência e geração](docs/sprint04/03-inferencia-e-geracao.md)     | Logits → probabilidades → token, laço autoregressivo                 |
| 4      | [Experimentos e análise](docs/sprint04/04-experimentos-e-analise.md) | Arquitetura, contexto, dropout, ablação, temperatura, top-k, custo   |
| 5      | [Visão geral](docs/sprint05/README.md)                               | Mapa das entregas, configuração do treino, principais resultados     |
| 5      | [Avaliação do modelo](docs/sprint05/01-avaliacao-do-modelo.md)       | Cross-entropy, perplexidade, perdas de treino e validação            |
| 5      | [Treinamento](docs/sprint05/02-treinamento.md)                       | Laço de treino, AdamW, hiperparâmetros, reprodução do livro          |
| 5      | [Experimentos de treinamento](docs/sprint05/03-experimentos-de-treinamento.md) | Épocas, taxa de aprendizado, lote, regularização, sobreajuste, custo |
| 5      | [Estratégias de geração](docs/sprint05/04-estrategias-de-geracao.md) | Gulosa, amostragem, temperatura e top-k; efeito da estratégia x efeito do treino |
| 5      | [Salvamento e carregamento](docs/sprint05/05-salvamento-e-carregamento.md) | Conteúdo do arquivo, ida e volta, geração com o modelo carregado, retomada do treino |
| 6      | [Visão geral](docs/sprint06/README.md)                               | Mapa das entregas, configuração, principais resultados              |
| 6      | [Pesos pré-treinados](docs/sprint06/01-pesos-pre-treinados.md)       | Origem e formato dos pesos, tabela de correspondência OpenAI → GPTModel, aleatório × pré-treinado |
| 6      | [Fine-tuning para classificação](docs/sprint06/02-fine-tuning-classificacao.md) | Dados, padding, cabeça de classificação, congelamento, camadas treináveis |
| 6      | [Avaliação do classificador](docs/sprint06/03-avaliacao-classificacao.md) | Antes × depois, precisão, revocação, F1, proporção real de spam, erros |
| 6      | [Fine-tuning por instruções](docs/sprint06/04-fine-tuning-instrucoes.md) | Formato Alpaca, padding por lote e −100, antes × depois, máscara da instrução, avaliação de respostas livres |
| Final  | [Relatório técnico (PDF)](docs/relatorio-final.pdf)                  | O projeto inteiro: metodologia, cada etapa, o modelo final, resultados consolidados, limitações |

## Avaliação

O Projeto LLM corresponde à nota A1/1, peso 4 na média semestral.

| Critério                                   | Peso |
| ------------------------------------------ | ---- |
| Quizzes individuais                        | 15%  |
| Implementações intermediárias e glossários | 25%  |
| Modelo LLM integrado                       | 25%  |
| Experimentação e análise dos resultados    | 15%  |
| Documentação técnica                       | 10%  |
| Apresentação e arguição individual         | 10%  |

A avaliação inclui **arguição individual**: cada integrante precisa saber explicar qualquer trecho do que foi entregue.

## Referência

RASCHKA, Sebastian. _Build a Large Language Model (From Scratch)_. Manning, 2024.
