# Sprint 6 - Exemplos do livro reproduzidos (capítulo 7)

Gerado por `experimentos/sprint06/livro_instrucoes.py`. Não editar à mão: rode o script novamente.

Continuação de [`livro.md`](livro.md) (L1-L8). Cada exemplo foi refeito com o código de `src/`, com a seed do livro (123) e em CPU, e comparado com o valor impresso. Contagens, Token IDs e textos conferem com igualdade exata (textos com o espaço em branco normalizado, porque o livro os imprime quebrados em linhas); perdas do log, na 3ª casa. O livro gerou o log e as respostas numa GPU A100 (p. 230); ver a L13. Fonte dos valores do livro: `tests/book_reference.py`.

## Resumo

**26 de 35 comparações conferem.**

| seção do livro | comparações | conferem |
| -------------- | ----------- | -------- |
| 7.2 | 8 | 8 |
| 7.3 | 6 | 6 |
| 7.4 | 2 | 2 |
| 7.5 | 2 | 2 |
| 7.6 | 14 | 5 |
| 7.7 | 3 | 3 |

Não conferem:
- 7.6: log do passo 5
- 7.6: log do passo 10
- 7.6: log do passo 15
- 7.6: log do passo 115
- 7.6: log do passo 120
- 7.6: log do passo 125
- 7.6: log do passo 130
- 7.6: log do passo 135
- 7.6: log do passo 230

## L9 - Seção 7.2: o conjunto de dados (p. 207-210)

**Exemplo do livro:** baixar o `instruction-data.json` (1 100 pares instrução / resposta), formatar duas entradas no estilo Alpaca e dividir em 85% / 10% / 5% sem embaralhar.

**Como foi refeito:** `load_instruction_data` (o mesmo arquivo, baixado de um commit fixo do repositório do livro e conferido pelo SHA-256), `format_input` e `format_response`, `split_instruction_data`.

| grandeza                      | livro                                              | obtido                                             | confere |
| ----------------------------- | -------------------------------------------------- | -------------------------------------------------- | ------- |
| entradas                      | 1100                                               | 1100                                               | sim     |
| `data[50]`                    | Identify the correct spelling of the following ... | Identify the correct spelling of the following ... | sim     |
| `data[50]` no formato Alpaca  | texto da p. 209-210                                | 248 caracteres                                     | sim     |
| `data[999]`                   | What is an antonym of 'complicated'?               | What is an antonym of 'complicated'?               | sim     |
| `data[999]` no formato Alpaca | texto da p. 209-210                                | 216 caracteres                                     | sim     |
| tamanho de train              | 935                                                | 935                                                | sim     |
| tamanho de validation         | 55                                                 | 55                                                 | sim     |
| tamanho de test               | 110                                                | 110                                                | sim     |

Além do livro: 775 das 1100 entradas (70%) têm o input vazio e saem sem a seção `### Input:`. Formatado e tokenizado, cada texto tem de 40 a 91 tokens (média 56.4), dos quais a resposta (com o cabeçalho `### Response:`) é 32% dos tokens: a maior parte de cada exemplo é o prompt, e só o preâmbulo e o cabeçalho `### Instruction:`, iguais em todas as entradas, somam 24 tokens.

## L10 - Seção 7.3: lotes, padding e o -100 (p. 211-222)

**Exemplo do livro:** o collate aplicado a três listas de tamanhos 5, 2 e 3; depois, três contas de cross-entropy mostrando que o alvo -100 não entra na perda.

**Como foi refeito:** `instruction_collate` e `F.cross_entropy`.

| tensor                  | livro                                                                               | obtido                                                                              | confere |
| ----------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ------- |
| entradas (p. 215)       | [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]             | [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]             | sim     |
| alvos sem -100 (p. 218) | [[1, 2, 3, 4, 50256], [6, 50256, 50256, 50256, 50256], [8, 9, 50256, 50256, 50256]] | [[1, 2, 3, 4, 50256], [6, 50256, 50256, 50256, 50256], [8, 9, 50256, 50256, 50256]] | sim     |
| alvos com -100 (p. 221) | [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]      | [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]      | sim     |

| cross-entropy          | livro                 | obtido | confere |
| ---------------------- | --------------------- | ------ | ------- |
| 2 alvos `[0, 1]`       | 1.1269                | 1.1269 | sim     |
| 3 alvos `[0, 1, 1]`    | 0.7936                | 0.7936 | sim     |
| 3 alvos `[0, 1, -100]` | igual à de 2 (1.1269) | 1.1269 | sim     |

Nos dados do capítulo, numa época de treino (928 exemplos): o padding por lote gera 65 080 posições, das quais 52 335 (80,4%) são alvos que contam -- o resto é padding trocado por -100. Completar tudo até a maior entrada do treino (91 tokens), como no capítulo 6, daria 84 448 posições, 30% a mais de conta para os mesmos alvos válidos.

## L11 - Seção 7.4: os DataLoaders (p. 223-226)

**Exemplo do livro:** loaders com lotes de 8, `allowed_max_length` 1 024, treino embaralhado sem o último lote incompleto; os shapes do loader de treino com seed 123.

**Como foi refeito:** `create_instruction_loaders`, com `torch.manual_seed(123)` antes.

| lotes de treino          | livro                       | obtido                      | confere |
| ------------------------ | --------------------------- | --------------------------- | ------- |
| primeiros lotes (p. 225) | [(8, 61), (8, 76), (8, 73)] | [(8, 61), (8, 76), (8, 73)] | sim     |
| últimos lotes (p. 226)   | [(8, 74), (8, 69)]          | [(8, 74), (8, 69)]          | sim     |

Lotes por época: 116 de treino, 7 de validação, 14 de teste. O comprimento T dos lotes de treino varia de 57 a 91 tokens (média 70.1): cada lote só é completado até a sua maior entrada.

## L12 - Seção 7.5: o GPT-2 medium antes do ajuste (p. 226-229)

**Exemplo do livro:** trocar o GPT-2 small pelo medium (355 M) -- o small tem capacidade de menos para seguir instruções (p. 226) -- e pedir a ele, ainda sem ajuste, a primeira instrução da validação, com 35 tokens gulosos.

**Como foi refeito:** `load_pretrained_gpt2("gpt2-medium")` e o `generate()` da Sprint 4.

| grandeza                          | livro                                                                                                                         | obtido                                                                                                                           | confere |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- | ------- |
| instrução de `val_data[0]`        | Convert the active sentence to passive: 'The chef cooks the meal every day.'                                                  | Convert the active sentence to passive: 'The chef cooks the meal every day.'                                                     | sim     |
| resposta antes do ajuste (p. 229) | ### Response: The chef cooks the meal every day. ### Instruction: Convert the active sentence to passive: 'The chef cooks the | ### Response:  The chef cooks the meal every day.  ### Instruction:  Convert the active sentence to passive: 'The chef cooks the | sim     |

O modelo tem 406 286 336 parâmetros: os 355 M do GPT-2 medium mais a cópia da tabela de tokens na cabeça de saída (51 M), que a carga de pesos põe em `out_head` porque o `GPTModel` não amarra as duas (ver o doc 01). Antes do ajuste ele cria a seção `### Response:`, porque continua o padrão do texto, mas repete a frase original e emenda outra `### Instruction:`: completa texto, não segue pedido.

## L13 - Seção 7.6: o fine-tuning (p. 229-232)

**Exemplo do livro:** perdas iniciais sobre 5 lotes de cada conjunto, com seed 123; depois, seed 123, AdamW com lr 5e-05 e weight decay 0.1 sobre todos os pesos, 2 épocas, avaliação a cada 5 passos sobre 5 lotes, amostra gulosa de 50 tokens a partir de `format_input(val_data[0])` no fim de cada época.

**Como foi refeito:** `instruction_loader_loss` (a média simples das perdas dos lotes, o `calc_loss_loader` do livro) e `finetune_instruction`, que chama o `train_model` da Sprint 5 com `evaluator=evaluate_instruction`.

| grandeza                    | livro (GPU)  | obtido (CPU, média do livro) | diferença | régua da Sprint 5 | confere |
| --------------------------- | ------------ | ---------------------------- | --------- | ----------------- | ------- |
| perda inicial de train      | 3.8259086609 | 3.8258961201                 | -1.3e-05  | 3.8235            | sim     |
| perda inicial de validation | 3.7619335651 | 3.7619211197                 | -1.2e-05  | 3.7563            | sim     |

A média do livro bate até a 5ª casa; a diferença é o arredondamento do float32 em outra máquina (a tolerância aqui é 5e-5). A coluna "régua da Sprint 5" é o `loader_loss`, que pondera cada lote por `numel()` -- contando as posições -100 e dando mais peso aos lotes longos: sobre os mesmos 5 lotes, erra já na 3ª casa. É por isso que o `train_model` recebeu o parâmetro `evaluator`.

**Log do treino** (o livro imprime só as linhas com valor na coluna dele):

| época | passo  | tokens vistos | treino | validação | livro (treino / validação) | diferença       | confere |
| ----- | ------ | ------------- | ------ | --------- | -------------------------- | --------------- | ------- |
| 1     | 000000 | 488           | 2.637  | 2.626     | 2.637 / 2.626              | +0.000 / +0.000 | sim     |
| 1     | 000005 | 3 320         | 1.174  | 1.102     | 1.174 / 1.103              | +0.000 / -0.001 | **NÃO** |
| 1     | 000010 | 6 088         | 0.872  | 0.945     | 0.872 / 0.944              | +0.000 / +0.001 | **NÃO** |
| 1     | 000015 | 8 968         | 0.856  | 0.906     | 0.857 / 0.906              | -0.001 / +0.000 | **NÃO** |
| 1     | 000020 | 11 912        | 0.776  | 0.881     | -                          | -               | -       |
| 1     | 000025 | 14 576        | 0.753  | 0.859     | -                          | -               | -       |
| 1     | 000030 | 17 232        | 0.798  | 0.836     | -                          | -               | -       |
| 1     | 000035 | 20 088        | 0.714  | 0.808     | -                          | -               | -       |
| 1     | 000040 | 22 784        | 0.672  | 0.806     | -                          | -               | -       |
| 1     | 000045 | 26 000        | 0.633  | 0.790     | -                          | -               | -       |
| 1     | 000050 | 28 816        | 0.662  | 0.783     | -                          | -               | -       |
| 1     | 000055 | 31 648        | 0.760  | 0.764     | -                          | -               | -       |
| 1     | 000060 | 34 352        | 0.719  | 0.743     | -                          | -               | -       |
| 1     | 000065 | 36 968        | 0.652  | 0.735     | -                          | -               | -       |
| 1     | 000070 | 39 832        | 0.532  | 0.729     | -                          | -               | -       |
| 1     | 000075 | 42 488        | 0.569  | 0.729     | -                          | -               | -       |
| 1     | 000080 | 45 088        | 0.605  | 0.725     | -                          | -               | -       |
| 1     | 000085 | 47 736        | 0.509  | 0.709     | -                          | -               | -       |
| 1     | 000090 | 50 568        | 0.562  | 0.691     | -                          | -               | -       |
| 1     | 000095 | 53 600        | 0.500  | 0.681     | -                          | -               | -       |
| 1     | 000100 | 56 560        | 0.502  | 0.677     | -                          | -               | -       |
| 1     | 000105 | 59 440        | 0.564  | 0.670     | -                          | -               | -       |
| 1     | 000110 | 62 232        | 0.555  | 0.667     | -                          | -               | -       |
| 1     | 000115 | 65 080        | 0.508  | 0.664     | 0.520 / 0.665              | -0.012 / -0.001 | **NÃO** |
| 2     | 000120 | 67 696        | 0.435  | 0.672     | 0.438 / 0.670              | -0.003 / +0.002 | **NÃO** |
| 2     | 000125 | 70 448        | 0.450  | 0.687     | 0.453 / 0.685              | -0.003 / +0.002 | **NÃO** |
| 2     | 000130 | 73 376        | 0.447  | 0.682     | 0.448 / 0.681              | -0.001 / +0.001 | **NÃO** |
| 2     | 000135 | 76 152        | 0.405  | 0.681     | 0.408 / 0.677              | -0.003 / +0.004 | **NÃO** |
| 2     | 000140 | 78 816        | 0.409  | 0.681     | -                          | -               | -       |
| 2     | 000145 | 81 672        | 0.368  | 0.681     | -                          | -               | -       |
| 2     | 000150 | 84 768        | 0.381  | 0.676     | -                          | -               | -       |
| 2     | 000155 | 87 368        | 0.412  | 0.676     | -                          | -               | -       |
| 2     | 000160 | 90 000        | 0.415  | 0.684     | -                          | -               | -       |
| 2     | 000165 | 92 880        | 0.379  | 0.686     | -                          | -               | -       |
| 2     | 000170 | 96 168        | 0.323  | 0.683     | -                          | -               | -       |
| 2     | 000175 | 98 768        | 0.337  | 0.671     | -                          | -               | -       |
| 2     | 000180 | 101 304       | 0.392  | 0.658     | -                          | -               | -       |
| 2     | 000185 | 104 160       | 0.415  | 0.660     | -                          | -               | -       |
| 2     | 000190 | 106 760       | 0.340  | 0.651     | -                          | -               | -       |
| 2     | 000195 | 109 560       | 0.330  | 0.638     | -                          | -               | -       |
| 2     | 000200 | 112 192       | 0.310  | 0.638     | -                          | -               | -       |
| 2     | 000205 | 114 936       | 0.351  | 0.634     | -                          | -               | -       |
| 2     | 000210 | 117 720       | 0.366  | 0.632     | -                          | -               | -       |
| 2     | 000215 | 120 560       | 0.396  | 0.636     | -                          | -               | -       |
| 2     | 000220 | 123 256       | 0.300  | 0.648     | -                          | -               | -       |
| 2     | 000225 | 125 888       | 0.348  | 0.660     | -                          | -               | -       |
| 2     | 000230 | 128 776       | 0.294  | 0.657     | 0.300 / 0.657              | -0.006 / +0.000 | **NÃO** |

Maior diferença para o livro nas 10 linhas impressas: 0.012 no passo 115.

**Amostras do fim de cada época** (50 tokens gulosos a partir do prompt de `val_data[0]`; mostradas a partir de `### Response:`):

| época | livro (p. 232)                                                                         | obtido                                                                                 | confere |
| ----- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- | ------- |
| 1     | Below is an instruction that describes a task. Write a response that appropriately ... | Below is an instruction that describes a task. Write a response that appropriately ... | sim     |
| 2     | Below is an instruction that describes a task. Write a response that appropriately ... | Below is an instruction that describes a task. Write a response that appropriately ... | sim     |

Tempo: 24.5 min em CPU (12.5, 11.9 min por época, dos quais 8.5 min em avaliação e amostras). O livro cita 0.87 min numa A100 e 15.78 min na CPU de um MacBook Air M3.

![Perdas de treino e validação no fine-tuning por instruções (figura 7.17 do livro)](figuras/livro-instrucoes-perdas.png)

Os valores da figura são os do log acima.

O modelo ajustado foi gravado em `checkpoints/sprint06-instrucoes-gpt2-medium.pth` (fora do controle de versão), de onde `instrucao_experimentos.py` e `demo.py` o leem.

## L14 - Seção 7.7: as respostas do teste (p. 233-238)

**Exemplo do livro:** gerar a resposta de cada uma das 110 entradas de teste (gulosa, até 256 tokens, parando no `<|endoftext|>`), tirar o prompt e o cabeçalho `### Response:` e gravar tudo em JSON.

**Como foi refeito:** `generate_test_responses` e `save_responses`. A extração corta no primeiro `<|endoftext|>` antes de decodificar: o `generate` do projeto anexa o marcador antes de parar, e o do livro não.

| instrução                                           | resposta do dataset                                           | livro (p. 235-236)                                                  | obtido                                                              | confere |
| --------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------- | ------- |
| Rewrite the sentence using a simile.                | The car is as fast as lightning.                              | The car is as fast as a bullet.                                     | The car is as fast as a bullet.                                     | sim     |
| What type of cloud is typically associated with ... | The type of cloud typically associated with thunderstorms ... | The type of cloud associated with thunderstorms is a cumulus cloud. | The type of cloud associated with thunderstorms is a cumulus cloud. | sim     |
| Name the author of 'Pride and Prejudice'.           | Jane Austen.                                                  | The author of 'Pride and Prejudice' is Jane Austen.                 | The author of 'Pride and Prejudice' is Jane Austen.                 | sim     |

As 110 respostas levaram 5.8 min (3.2 s cada; o livro cita 1 min numa A100 e 6 min num M3). 109 de 110 terminaram sozinhas no `<|endoftext|>`; as respostas têm de 8 a 256 tokens (média 21.4). Gravadas em `resultados/respostas-livro.json`, de onde `avaliacao_instrucoes.py` calcula as métricas.

Configuração: `{'model_name': 'gpt2-medium', 'drop_rate': 0.0, 'batch_size': 8, 'allowed_max_length': 1024, 'mask_prompt': False, 'num_epochs': 2, 'learning_rate': 5e-05, 'weight_decay': 0.1, 'eval_freq': 5, 'eval_iter': 5, 'seed': 123, 'sample_tokens': 50, 'response_tokens': 256}`.

Tempo total do script: 30.8 min.
