# Sprint 6 - Experimentos do carregamento de pesos pré-treinados (Entregável 2)

Gerado por `experimentos/sprint06/pesos_experimentos.py`. Não editar à mão: rode o script novamente.

## P1 - A correspondência entre o arquivo da OpenAI e o GPTModel

**Pergunta:** como cada tensor publicado pela OpenAI chega a um parâmetro do `GPTModel` da Sprint 4? A tabela é a de `gpt2_weight_map(12)`, mostrada para as peças globais e para o bloco 0 (os outros 11 blocos repetem o bloco 0 trocando o índice).

| no arquivo               | shape        | operação                 | no GPTModel                                   | shape        |
| ------------------------ | ------------ | ------------------------ | --------------------------------------------- | ------------ |
| `wte.weight`             | (50257, 768) | cópia                    | `embedding.token_embedding.table.weight`      | (50257, 768) |
| `wpe.weight`             | (1024, 768)  | cópia                    | `embedding.positional_embedding.table.weight` | (1024, 768)  |
| `h.0.ln_1.weight`        | (768,)       | cópia                    | `trf_blocks.0.norm1.scale`                    | (768,)       |
| `h.0.ln_1.bias`          | (768,)       | cópia                    | `trf_blocks.0.norm1.shift`                    | (768,)       |
| `h.0.attn.c_attn.weight` | (768, 2304)  | terço 1 de 3, transposta | `trf_blocks.0.att.W_query.weight`             | (768, 768)   |
| `h.0.attn.c_attn.bias`   | (2304,)      | terço 1 de 3             | `trf_blocks.0.att.W_query.bias`               | (768,)       |
| `h.0.attn.c_attn.weight` | (768, 2304)  | terço 2 de 3, transposta | `trf_blocks.0.att.W_key.weight`               | (768, 768)   |
| `h.0.attn.c_attn.bias`   | (2304,)      | terço 2 de 3             | `trf_blocks.0.att.W_key.bias`                 | (768,)       |
| `h.0.attn.c_attn.weight` | (768, 2304)  | terço 3 de 3, transposta | `trf_blocks.0.att.W_value.weight`             | (768, 768)   |
| `h.0.attn.c_attn.bias`   | (2304,)      | terço 3 de 3             | `trf_blocks.0.att.W_value.bias`               | (768,)       |
| `h.0.attn.c_proj.weight` | (768, 768)   | transposta               | `trf_blocks.0.att.out_proj.weight`            | (768, 768)   |
| `h.0.attn.c_proj.bias`   | (768,)       | cópia                    | `trf_blocks.0.att.out_proj.bias`              | (768,)       |
| `h.0.ln_2.weight`        | (768,)       | cópia                    | `trf_blocks.0.norm2.scale`                    | (768,)       |
| `h.0.ln_2.bias`          | (768,)       | cópia                    | `trf_blocks.0.norm2.shift`                    | (768,)       |
| `h.0.mlp.c_fc.weight`    | (768, 3072)  | transposta               | `trf_blocks.0.ff.layers.0.weight`             | (3072, 768)  |
| `h.0.mlp.c_fc.bias`      | (3072,)      | cópia                    | `trf_blocks.0.ff.layers.0.bias`               | (3072,)      |
| `h.0.mlp.c_proj.weight`  | (3072, 768)  | transposta               | `trf_blocks.0.ff.layers.2.weight`             | (768, 3072)  |
| `h.0.mlp.c_proj.bias`    | (768,)       | cópia                    | `trf_blocks.0.ff.layers.2.bias`               | (768,)       |
| `ln_f.weight`            | (768,)       | cópia                    | `final_norm.scale`                            | (768,)       |
| `ln_f.bias`              | (768,)       | cópia                    | `final_norm.shift`                            | (768,)       |
| `wte.weight`             | (50257, 768) | cópia                    | `out_head.weight`                             | (50257, 768) |

| grandeza                                             | valor                                 |
| ---------------------------------------------------- | ------------------------------------- |
| tamanho do arquivo                                   | 523 MB                                |
| tensores no arquivo                                  | 160 (148 pesos + 12 máscaras causais) |
| linhas da tabela (parâmetros do GPTModel)            | 197 (= 197 parâmetros)                |
| linhas com transposição                              | 72                                    |
| linhas que pegam um terço do c_attn                  | 72 (Q, K e V: peso e bias, 12 blocos) |
| valores lidos do arquivo                             | 124 439 808                           |
| valores escritos no modelo                           | 163 037 184                           |
| diferença (tabela de tokens copiada para a cabeça)   | 38 597 376                            |
| máscaras do arquivo iguais à causal_mask da Sprint 3 | sim                                   |
| tempo de carga (ler o arquivo e copiar)              | 0.7 s                                 |

A máscara do arquivo usa a convenção oposta à do projeto (1 = pode atender; na Sprint 3, `True` = bloqueado): as duas coincidem depois de negar uma delas. Ela não é peso -- nada nela é aprendido --, e o `GPTModel` a recria como buffer; por isso é ignorada na carga.

## P2 - Aleatório x treinado no conto x pré-treinado

**Pergunta:** o que os pesos da OpenAI dão que o treino da Sprint 5 não dá? Três estados da mesma arquitetura (GPT-2 small):

- **aleatório**: `GPTModel(pretrained_config('gpt2-small'))` com seed 123, sem treino;
- **treinado no conto**: o treino do capítulo 5 (`BOOK_MODEL_CONFIG`, `BOOK_TRAINING_CONFIG`: 10 épocas sobre 90% do The Verdict, ~4 600 tokens);
- **pré-treinado**: os pesos da OpenAI (WebText, ~40 GB de texto da web), sem nenhum ajuste.

Avaliação em lotes de 2 x 256 tokens sem sobreposição: o treino e a validação do conto (os loaders do capítulo 5) e um texto que nenhum dos três viu, 400 mensagens de SMS legítimas (7 936 tokens).

| modelo            | texto                   | perda  | perplexidade | acerto do próximo token |
| ----------------- | ----------------------- | ------ | ------------ | ----------------------- |
| aleatório         | The Verdict - treino    | 10.981 | 58 769       | 0,0%                    |
| aleatório         | The Verdict - validação | 11.013 | 60 651       | 0,0%                    |
| aleatório         | SMS (ham)               | 11.002 | 59 972       | 0,0%                    |
| treinado no conto | The Verdict - treino    | 0.298  | 1,35         | 95,1%                   |
| treinado no conto | The Verdict - validação | 6.526  | 683          | 11,9%                   |
| treinado no conto | SMS (ham)               | 9.688  | 16 129       | 2,9%                    |
| pré-treinado      | The Verdict - treino    | 3.755  | 42,72        | 31,4%                   |
| pré-treinado      | The Verdict - validação | 3.560  | 35,15        | 31,8%                   |
| pré-treinado      | SMS (ham)               | 4.942  | 140          | 21,4%                   |

O treino no conto levou 3.7 min.

![Perda por texto e estado dos pesos](figuras/pesos-estados.png)

Os valores da figura são os da coluna "perda" da tabela acima.

**Texto gerado** (25 tokens; gulosa, e amostragem com top-k 50 e temperatura 1 com gerador de seed 42):

| contexto                 | modelo            | gulosa                                                                                                                                                                           | amostragem                                                                                                                                                                                     |
| ------------------------ | ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Every effort moves you` | aleatório         | `Every effort moves youarcity warrQu motivateYS Coreints kernel 220redited Tooth m BLACK econom soloador CostPaTesformation Chow metabolism congratTime operation`               | `Every effort moves you2009Knightgov safeguard steadfastzinski Celsius Shelley babysitzer bottomop sooner shouts217 McKenna harvestedaddedgraarp discsbrush exacerb cortical`                 |
| `Every effort moves you` | treinado no conto | `Every effort moves you know," was one of the axioms he laid down across the Sevres and silver of an exquisitely appointed lun`                                                  | `Every effort moves you know began to work surprise, in down." "--as such--had not."   For-- here;`                                                                                            |
| `Every effort moves you` | pré-treinado      | `Every effort moves you forward.  The first step is to understand the importance of your work.  The second step is to understand the`                                            | `Every effort moves you forward and takes you into the future.  The Great American Dream: A new generation of people.  The Great`                                                              |
| `The meaning of life is` | aleatório         | `The meaning of life is comeback cueVE blown Run↑242ipel blockers yeaChange {* PROGRAM1024ensity segregated Sl loaf constructed Steel eternity trained eyed Domestic instituted` | `The meaning of life is cuff licensed ~/. MiracleThread irrigation tracts popular biod Vic officially connected956 Exclusive Prize INT956Ghostaming respectful Calls scrutinyOLDatoninforcing` |
| `The meaning of life is` | treinado no conto | `The meaning of life is to work on--forming, as it were, so inevitably the background of the house."  "I didn't about`                                                           | `The meaning of life is to work on a little wild--I felt him deprecating laugh: "Yes--she's an awful simpleton,`                                                                               |
| `The meaning of life is` | pré-treinado      | `The meaning of life is not the same as the meaning of death.  The meaning of life is not the same as the meaning of death.`                                                     | `The meaning of life is not just defined by the laws in which the child gets to reside, like a law concerning the legal age of a person.`                                                      |
| `Machine learning is`    | aleatório         | `Machine learning is bounce bool pursuits slit!!popular Katie Baptistalkyrie uterusje Mess unabvil�utingör Ü RandomRedditor beg Clarence BeltProfessionalManufactonnaissance`    | `Machine learning is cannabinoidsPrivatelicense burdenumption noblesvidilion blame possibleDave warn bulbs attractiveness nationallyhoodfore)). Flo surveyshig happening� Esp fetus`           |
| `Machine learning is`    | treinado no conto | `Machine learning is so that he chucked his pictures too? I haven't seen a single one in the house."`                                                                            | `Machine learning is more?" He, and pushed one of the deep, and uncertain. Of course, my work, and went on`                                                                                    |
| `Machine learning is`    | pré-treinado      | `Machine learning is a very powerful tool for learning about the world around us. It's a tool that can help us understand the world around us`                                   | `Machine learning is more than just a tool. It has more than 200,000 applications and a market valuation of $50bn, and is`                                                                     |

## P3 - O que cada parte dos pesos carrega

**Pergunta:** o conhecimento do modelo está espalhado por igual? O modelo pré-treinado com UMA peça trocada pelos valores que ela teria num modelo recém-criado (seed 123): os sorteios da inicialização para embeddings e blocos, e scale 1 / shift 0 para as normas.

| peça sorteada de novo      | The Verdict - validação (variação) | SMS (variação)   |
| -------------------------- | ---------------------------------- | ---------------- |
| nenhuma (pré-treinado)     | 3.560                              | 4.942            |
| tabela de tokens (wte)     | 8.161 (+4.602)                     | 8.619 (+3.677)   |
| posições (wpe)             | 7.757 (+4.197)                     | 8.372 (+3.430)   |
| bloco 0                    | 7.835 (+4.275)                     | 8.535 (+3.593)   |
| bloco 1                    | 3.698 (+0.139)                     | 5.015 (+0.074)   |
| bloco 2                    | 3.734 (+0.174)                     | 5.049 (+0.108)   |
| bloco 3                    | 3.721 (+0.162)                     | 5.050 (+0.109)   |
| bloco 4                    | 3.715 (+0.155)                     | 5.087 (+0.145)   |
| bloco 5                    | 3.657 (+0.097)                     | 5.081 (+0.140)   |
| bloco 6                    | 3.679 (+0.119)                     | 5.049 (+0.108)   |
| bloco 7                    | 3.649 (+0.089)                     | 5.061 (+0.119)   |
| bloco 8                    | 3.663 (+0.104)                     | 5.045 (+0.103)   |
| bloco 9                    | 3.685 (+0.125)                     | 5.070 (+0.128)   |
| bloco 10                   | 3.809 (+0.250)                     | 5.078 (+0.137)   |
| bloco 11                   | 5.223 (+1.663)                     | 7.172 (+2.230)   |
| todas as normas dos blocos | 8.440 (+4.880)                     | 9.054 (+4.112)   |
| norma final                | 17.755 (+14.195)                   | 21.789 (+16.847) |
| cabeça de saída            | 20.872 (+17.313)                   | 19.557 (+14.615) |

![Aumento da perda por peça sorteada de novo](figuras/pesos-ablacao.png)

Os valores da figura são os da coluna "SMS (variação)" acima.

## P4 - Erros de correspondência

**Pergunta:** o livro diz que um erro na carga apareceria como texto incoerente (p. 166). Que erros o carregador recusa sozinho, e quais passam calados? Cada linha é a carga correta seguida de UM erro.

| erro                                                             | recusado na carga | perda: Verdict val. | perda: SMS | texto gerado (gulosa, 15 tokens) ou mensagem de erro                                                                     |
| ---------------------------------------------------------------- | ----------------- | ------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------ |
| nenhum (carga correta)                                           | não               | 3.560               | 4.942      | `Every effort moves you forward.  The first step is to understand the importance of your work`                           |
| c_proj da atenção sem transpor (matriz quadrada)                 | não               | 7.381               | 7.839      | `Every effort moves you the the the the the the the the the the the the the the the`                                     |
| Q e K trocadas                                                   | não               | 7.341               | 8.479      | `Every effort moves you, the the the the the the the the the the the the the the`                                        |
| K e V trocadas                                                   | não               | 9.874               | 10.969     | `Every effort moves you- [ [ [ [ [ [ [ [ [ . . . . .`                                                                    |
| bias de Q, K e V de fora (zerado)                                | não               | 4.576               | 6.024      | `Every effort moves you  " " " " " " " " " " " " "`                                                                      |
| LayerNorms de fora (scale 1, shift 0)                            | não               | 14.543              | 15.757     | `Every effort moves you��橶橶橶�,��� the,,,��� the the the the`                                                             |
| cabeça sorteada em vez da cópia de wte                           | não               | 19.732              | 18.916     | `Every effort moves you rapes Fitzpatrickiverseiverseiverse classifiedGeneralupload 08 ());iverseiverseiverse 08package` |
| c_fc da FeedForward sem transpor                                 | sim               | -                   | -          | shape não bate em h.0.mlp.c_fc.weight -> trf_blocks.0.ff.layers.0.weight (transposta): arquivo (768, 3072), ...          |
| um bloco a menos no arquivo                                      | sim               | -                   | -          | n_layers: o arquivo tem 11 blocos, o modelo 12                                                                           |
| tensor a mais no arquivo (lm_head)                               | sim               | -                   | -          | tensores do arquivo sem destino no modelo: ['lm_head.weight']                                                            |
| modelo com a configuração do capítulo 5 (contexto 256, sem bias) | sim               | -                   | -          | context_length: arquivo 1024, modelo 256 / qkv_bias: o arquivo tem bias nas projeções Q, K e V e o modelo foi ...        |

## P5 - Tamanho: GPT-2 small x medium (exercício 5.6)

**Pergunta:** o que muda ao trocar o tamanho? O código é o mesmo -- só o nome passado a `load_pretrained_gpt2` --, e a tabela de correspondência cresce com o número de blocos.

| modelo      | blocos / emb_dim / cabeças | parâmetros  | arquivo | linhas da tabela | carga | por token gerado | perda: Verdict val. | perda: SMS |
| ----------- | -------------------------- | ----------- | ------- | ---------------- | ----- | ---------------- | ------------------- | ---------- |
| gpt2-small  | 12 / 768 / 12              | 163 037 184 | 523 MB  | 197              | 1.3 s | 28 ms            | 3.560               | 4.942      |
| gpt2-medium | 24 / 1024 / 16             | 406 286 336 | 1450 MB | 389              | 3.9 s | 71 ms            | 3.359               | 4.756      |

| modelo      | geração gulosa (25 tokens)                                                                                                            |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| gpt2-small  | `Every effort moves you forward.  The first step is to understand the importance of your work.  The second step is to understand the` |
| gpt2-medium | `Every effort moves you forward, but you must be careful. You must not let your guard down. You must not let your guard down."`       |

Tempo total do script: 8.3 min.
