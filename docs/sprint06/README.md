# Sprint 6 — Pesos pré-treinados e fine-tuning (seção 5.5, capítulos 6 e 7)

**Do modelo treinado do zero ao modelo adaptado.** Até a Sprint 5, todo peso do projeto saiu de um sorteio e de um treino sobre um conto de 5 mil tokens. A Sprint 6 troca o ponto de partida: os pesos que a OpenAI treinou no GPT-2 entram no `GPTModel` da Sprint 4, tensor por tensor, e o modelo passa a escrever inglês fluente sem um passo de treino nosso. Sobre esse modelo, o fine-tuning o adapta a uma tarefa: classificar mensagens de SMS como spam ou não spam (capítulo 6), trocando só a camada de saída e treinando só o topo da pilha, e seguir instruções em linguagem natural (capítulo 7).

```
Hugging Face (OpenAI) ─▶ model.safetensors ─▶ tabela de correspondência ─▶ GPTModel (Sprint 4) com os pesos do GPT-2
                                                                              │
              ┌───────────────────────────────────────────────────────────────┴──────────────────────────────┐
              ▼                                                                                              ▼
SMS Spam ─▶ balanceamento ─▶ padding ─▶ lotes (8, 120)                               instruções ─▶ formato Alpaca ─▶ lotes
cabeça Linear(768 → 2) + congelamento ─▶ cross-entropy na última posição            mesma cabeça, mesmo laço da Sprint 5
       ─▶ classificador: "spam" / "not spam"                                                ─▶ respostas a instruções
```

---

## Mapa das entregas

| Entregável | Código | Testes | Experimentos | Documento |
| ---------- | ------ | ------ | ------------ | --------- |
| 1 — Glossário | — | — | — | [`glossarios/`](../../glossarios/) (por integrante) |
| 2 — Carregamento de pesos pré-treinados | [`src/pretrained/`](../../src/pretrained/) | [`test_pretrained.py`](../../tests/test_pretrained.py) | P1–P5, L1–L2 | [01-pesos-pre-treinados.md](01-pesos-pre-treinados.md) |
| 3 — Fine-tuning para classificação | [`src/classification/`](../../src/classification/) | [`test_classification.py`](../../tests/test_classification.py) | F1–F3, L3–L8 | [02-fine-tuning-classificacao.md](02-fine-tuning-classificacao.md) |
| 4 — Avaliação do modelo de classificação | [`metrics.py`](../../src/classification/metrics.py) | [`test_classification.py`](../../tests/test_classification.py) | A1–A6 | [03-avaliacao-classificacao.md](03-avaliacao-classificacao.md) |
| 5 — Fine-tuning para seguir instruções | [`src/instruction/`](../../src/instruction/) | [`test_instruction.py`](../../tests/test_instruction.py) | I1–I4, L9–L14 | [04-fine-tuning-instrucoes.md](04-fine-tuning-instrucoes.md) |
| Integração final do repositório | [`demo.py`](../../demo.py) | — | [`resultados/demo.md`](../../experimentos/sprint06/resultados/demo.md) | ["O modelo final" no README](../../README.md#o-modelo-final), [relatório técnico](../relatorio-final.pdf) |
| Exemplos do livro (seção 5.5, capítulo 6) | — | [`test_book_checkpoints_ch6.py`](../../tests/test_book_checkpoints_ch6.py) | L1–L8 | [`resultados/livro.md`](../../experimentos/sprint06/resultados/livro.md) |
| Exemplos do livro (capítulo 7) | — | [`test_book_checkpoints_ch7.py`](../../tests/test_book_checkpoints_ch7.py) | L9–L14 | [`resultados/livro-instrucoes.md`](../../experimentos/sprint06/resultados/livro-instrucoes.md) |

---

## Organização do código

```
src/pretrained/               Entregável 2
├── download.py               download_gpt2: revisão, tamanho e SHA-256 fixados; checkpoints/gpt2/<tamanho>/
├── safetensors.py            SafetensorsFile (leitura sob demanda), save_safetensors — sem dependência nova
└── gpt2.py                   pretrained_config, gpt2_weight_map (a tabela), load_gpt2_weights, load_pretrained_gpt2

src/classification/           Entregáveis 3 e 4
├── config.py                 ClassificationConfig, BOOK_CLASSIFICATION_CONFIG
├── data.py                   load_sms_spam, balance_by_undersampling, random_split, ClassificationDataset, loaders
├── model.py                  add_classification_head, freeze_for_classification, save/load_classifier
├── metrics.py                perda e acurácia numa posição, predict, matriz de confusão, precisão/revocação/F1, classify_text
└── trainer.py                train_classifier (o laço), build_classifier, finetune_classifier

src/instruction/              Entregável 5
├── config.py                 InstructionConfig, BOOK_INSTRUCTION_CONFIG
├── data.py                   load_instruction_data, formato Alpaca, divisão, InstructionDataset, instruction_collate, loaders
├── trainer.py                instruction_loader_loss (média das médias, a do livro), finetune_instruction (o laço da Sprint 5)
├── responses.py              generate_response (corta no <|endoftext|>), respostas do teste em JSON
├── evaluation.py             acerto exato, F1 de palavras, ROUGE-L; o juiz do livro pelo Ollama (opcional)
└── model.py                  save/load_instruction_model

experimentos/sprint06/
├── comum.py                  relatório e estilo da Sprint 4, curvas, o classificador e o modelo de instruções em arquivo
├── livro_exemplos.py         L1–L8 → resultados/livro.md            (~12 min; grava checkpoints/sprint06-classificador-spam.pth)
├── pesos_experimentos.py     P1–P5 → resultados/pesos.md            (~9 min; baixa o GPT-2 medium na 1ª vez)
├── classificacao_experimentos.py F1–F3 → resultados/classificacao.md (~1h30)
├── avaliacao_experimentos.py A1–A6 → resultados/avaliacao.md        (~15 min)
├── rodar_instrucoes.py       os três abaixo em ordem, com log em experimentos/logs/ (~1 h; reserva ~11,5 GB de RAM)
├── livro_instrucoes.py       L9–L14 → resultados/livro-instrucoes.md (~31 min; grava checkpoints/sprint06-instrucoes-gpt2-medium.pth)
├── instrucao_experimentos.py I1–I2 → resultados/instrucoes.md       (~31 min)
├── avaliacao_instrucoes.py   I3–I4 → resultados/instrucoes-avaliacao.md (segundos)
└── resultados/figuras/
```

Dependências entre pacotes: `pretrained` usa `model`; `classification` usa `pretrained`, `model` e `dataset`; `instruction` usa `pretrained`, `model`, `generation`, `training` e `dataset`. A única mudança em código de sprints anteriores é o parâmetro `evaluator` do `train_model` (Sprint 5), cujo padrão mantém o comportamento antigo. Nenhum pacote das sprints anteriores depende dos novos — o `GPTModel` continua sem saber de onde vêm os pesos. Nada novo em `requirements.txt`: o safetensors é lido por um módulo próprio, e o sorteio do pandas que o livro usa é chamado direto no NumPy.

---

## Configuração

| | Carregamento (seção 5.5) | Fine-tuning para classificação (capítulo 6) | Fine-tuning por instruções (capítulo 7) |
| - | ------------------------ | ------------------------------------------- | --------------------------------------- |
| Modelo | `pretrained_config("gpt2-small")`: GPT-2 small, contexto 1 024, bias em Q/K/V — 163 037 184 parâmetros (124 M + cópia da tabela de tokens na cabeça) | o mesmo corpo, cabeça `Linear(768 → 2)` — 124 441 346 parâmetros | `pretrained_config("gpt2-medium")`: GPT-2 medium, cabeça original — 406 286 336 parâmetros (355 M + cópia da tabela de tokens) |
| Pesos | OpenAI via Hugging Face (`openai-community/gpt2`, revisão fixada) | os pesos da OpenAI; a cabeça sorteada com seed 123 | OpenAI via Hugging Face (`openai-community/gpt2-medium`, revisão fixada) |
| Treináveis | — | cabeça, norma final e último bloco: 7 090 946 (5,7%) | todos |
| Dados | — | SMS Spam Collection balanceado: 1 045 / 149 / 300 mensagens, padding até 120 tokens | `instruction-data.json`: 935 / 55 / 110 pares, formato Alpaca, padding por lote, −100 nos alvos de padding |
| Treino | — | AdamW, lr 5·10⁻⁵, weight decay 0,1, lotes de 8, 5 épocas | AdamW, lr 5·10⁻⁵, weight decay 0,1, lotes de 8, 2 épocas |
| Seed | 123 | 123 | 123 |

Como na Sprint 5, todo treino dos relatórios roda em **CPU**, a máquina de referência do projeto; é nela que os números do livro são reproduzidos.

---

## Principais resultados

- **O projeto reproduz a seção 5.5 e o capítulo 6 número a número**: 71 de 71 comparações, dos 24 valores da tabela de tokens impressos no livro e do texto gerado com os pesos carregados ao log inteiro do fine-tuning e às acurácias finais (97,21% / 97,32% / 95,67%), refeito em CPU em 8,5 min.
- **Os pesos são os da OpenAI, sem TensorFlow**: o arquivo do Hugging Face (523 MB) traz os mesmos números do checkpoint que o livro baixa. A carga é uma tabela de 197 linhas — nomes traduzidos, 72 transposições, Q/K/V cortadas de uma matriz só, a tabela de tokens copiada para a cabeça, as 12 máscaras causais ignoradas (e conferidas iguais às da Sprint 3).
- **Pesos aleatórios × pré-treinados, prevendo texto**: na mesma arquitetura, pesos sorteados têm perda 11,0 em qualquer texto; os do treino da Sprint 5 decoram o conto (0,30 no treino, 6,5 na validação) e quase nada transferem a SMS (9,7); os da OpenAI, sem nunca terem sido ajustados ao conto, chegam a 3,56 na validação dele e 4,94 em SMS, com 32% de acerto do próximo token.
- **O conhecimento está nas pontas da pilha**: devolver ao valor inicial o bloco 0 ou a tabela de tokens custa +4 nats; qualquer um dos blocos 1 a 10, só +0,1 a +0,25; as normas (0,03% dos parâmetros), +4,9.
- **Os erros de carga que passam calados são os de conteúdo**: uma matriz quadrada sem transpor, Q e K trocadas ou o bias de Q/K/V de fora carregam sem erro e só aparecem no texto ("the the the..."); os de estrutura (shape, bloco faltando, tensor sobrando) a carga recusa.
- **Quais camadas treinar**: só a cabeça (1 538 pesos) dá 80,7%, abaixo da regra do comprimento; liberar o último bloco, como o livro, sobe para 95,67%; o modelo inteiro, 96,67% — exatamente o exercício 6.2 do livro —, por 2,5 vezes o tempo e 17 vezes a memória do otimizador. Lendo a primeira posição, 75,67%, o mesmo que uma tabela do primeiro token (77,67%): é tudo o que a máscara causal deixa a posição 0 ver.
- **Pesos aleatórios × pré-treinados, classificando**: partindo de pesos sorteados, o mesmo fine-tuning chega a 94,0% (último bloco) e 92,3% (modelo inteiro). Nesta tarefa, quase toda lexical, o pré-treino vale 1,7 a 4,3 pontos de acurácia e aparece sobretudo na generalização: 1,5 ponto entre treino e teste, contra 6 a 7 nos aleatórios, que decoram as mensagens.
- **O classificador lê o conteúdo, mas usa o comprimento**: a regra "spam se tiver mais de 31 tokens" acerta 83% do teste; o classificador, 95,67% — 98,8% onde comprimento e classe concordam e 80% onde discordam (71% nas spam curtas). Sem o padding do treino, cai para 50%.
- **O projeto reproduz o capítulo 7**: dados, formato, lotes, máscara de padding, perdas iniciais (até a 5ª casa), as amostras de cada época e as três respostas que o livro imprime saem iguais; o log do treino difere na 3ª casa (até 0,012), CPU contra a GPU A100 do livro — 26 de 35 comparações.
- **O fine-tuning por instruções ensina comportamento**: sem ajuste, o GPT-2 medium inventa cabeçalhos e nunca para; ajustado, responde no formato e para sozinho em 109 de 110 respostas. Na resposta, a perplexidade cai de 11,3 para 2,2. O conteúdo vem do pré-treino: onde o modelo não sabe ("o símbolo do cloro é CH3"), a resposta tem a forma certa e o conteúdo errado.
- **Avaliar texto livre é difícil**: 15,5% de acerto exato, F1 de palavras 0,59. As métricas de palavras medem semelhança com a referência, não correção (uma resposta errada pode ter F1 0,83, uma certa 0,40); o juiz por LLM do livro (Llama 3) separa os dois casos e fica pronto para rodar onde houver ~16 GB de RAM. Mascarar a instrução no treino (exercício 7.2) melhora a perda da resposta (0,775 contra 0,807), mas não muda as respostas de forma mensurável.
- **O número do livro é um pouco otimista**: 37 das 300 mensagens de teste são cópias de mensagens do treino; nas 263 inéditas, a acurácia é 95,06% (F1 0,943). E na proporção real de spam (13,4%), com a mesma especificidade (97,2% nas 4 078 ham descartadas), a precisão cai de 97,9% para ~84%.

---

## Como reproduzir

```bash
# testes da Sprint 6 (sem pytest)
python tests/test_pretrained.py             # 14, poucos segundos
python tests/test_classification.py         # 18, ~30 s
python tests/test_book_checkpoints_ch6.py   # 10, ~1 min (na 1ª vez baixa o GPT-2 small, 523 MB)
python tests/test_instruction.py            # 26, ~15 s
python tests/test_book_checkpoints_ch7.py   # 6, ~1-2 min (na 1ª vez baixa o GPT-2 medium, 1,4 GB, e o dataset)

# experimentos — regeneram experimentos/sprint06/resultados/ e as figuras
python experimentos/sprint06/livro_exemplos.py          # rode antes da avaliação: grava o classificador
python experimentos/sprint06/pesos_experimentos.py
python experimentos/sprint06/avaliacao_experimentos.py
python experimentos/sprint06/classificacao_experimentos.py
python experimentos/sprint06/classificacao_experimentos.py --rapido   # só confere que o script roda

# Entregável 5: os três scripts em ordem (~1 h em CPU; reserva ~11,5 GB de RAM)
python experimentos/sprint06/rodar_instrucoes.py
python experimentos/sprint06/rodar_instrucoes.py --a-partir-de 2      # retoma do passo 2 se o 1 já terminou
python experimentos/sprint06/livro_instrucoes.py --rapido             # GPT-2 small, ~2 min: só confere que roda

# integração: o modelo final de ponta a ponta; --salvar regrava resultados/demo.md
python demo.py --salvar
```

Seeds fixas: duas execuções produzem as mesmas tabelas, exceto pelas colunas de tempo. Os pesos do GPT-2 (`checkpoints/gpt2/`), o classificador treinado (`checkpoints/sprint06-classificador-spam.pth`) e o modelo de instruções (`checkpoints/sprint06-instrucoes-gpt2-medium.pth`) não são versionados; os scripts os baixam ou recriam.

---

## Como usar em outro código

```python
from src.pretrained import load_pretrained_gpt2
from src.generation import generate_text
from src.tokenizer import BPETokenizer

gpt2 = load_pretrained_gpt2("gpt2-small")          # ou "gpt2-medium", "gpt2-large", "gpt2-xl"
generate_text(gpt2, BPETokenizer(), "Every effort moves you", 25, temperature=1.0, top_k=50)
```

```python
import torch
from src.classification import (BOOK_CLASSIFICATION_CONFIG, classify_text, create_classification_loaders,
                                finetune_classifier, prepare_spam_splits)

splits = prepare_spam_splits()                       # baixa o SMS Spam Collection na 1ª vez
torch.manual_seed(123)
loaders = create_classification_loaders(splits, BPETokenizer())
run = finetune_classifier(BOOK_CLASSIFICATION_CONFIG, loaders.train, loaders.validation)
classify_text(run.model, BPETokenizer(), "Hey, are we still on for dinner tonight?", loaders.max_length)
# -> ("not spam", probabilidade da classe)
```

`save_classifier` / `load_classifier` gravam e remontam o classificador com a arquitetura e o `max_length` junto, no mesmo espírito do `save_checkpoint` da Sprint 5.

```python
from src.instruction import generate_response, load_instruction_model

ajustado = load_instruction_model("checkpoints/sprint06-instrucoes-gpt2-medium.pth")   # gravado por livro_instrucoes.py
generate_response(ajustado.model, BPETokenizer(), {"instruction": "What is the capital of Denmark?", "input": ""})
# -> ModelResponse(text='The capital of Denmark is Copenhagen.', stopped=True, new_tokens=13)
```
