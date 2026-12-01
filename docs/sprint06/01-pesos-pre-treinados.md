# Entregável 2 — Carregamento de pesos pré-treinados

**A arquitetura é a mesma; os números dentro dela, não.** O `GPTModel` da Sprint 4 com a configuração do GPT-2 small tem 124 milhões de pesos. Na Sprint 5, eles começavam sorteados e eram ajustados sobre um conto de 5 mil tokens. Aqui eles são substituídos, um a um, pelos que a OpenAI obteve treinando o GPT-2 em ~40 GB de texto da web — o pré-treino que o livro estima em dezenas a centenas de milhares de dólares (p. 161). Este documento explica de onde vêm os pesos e em que formato, como cada tensor publicado pela OpenAI é associado ao componente correspondente do `GPTModel` ([`src/pretrained/gpt2.py`](../../src/pretrained/gpt2.py)), como se sabe que a carga está certa, e o que muda no comportamento do modelo entre pesos aleatórios e pré-treinados. Os números vêm de [`livro.md`](../../experimentos/sprint06/resultados/livro.md) (L1 e L2) e de [`pesos.md`](../../experimentos/sprint06/resultados/pesos.md) (P1 a P5).

---

## 1. De onde vêm os pesos

O livro baixa os pesos no formato em que a OpenAI os publicou em 2019, um checkpoint do TensorFlow (`model.ckpt.data-00000-of-00001`, 498 MB), e para lê-los pede a instalação do TensorFlow inteiro (p. 161). O projeto baixa os **mesmos pesos** da conta da OpenAI no Hugging Face (`openai-community/gpt2`), no formato safetensors, e os lê com um módulo próprio de ~200 linhas ([`safetensors.py`](../../src/pretrained/safetensors.py)). Nenhuma dependência nova entra no `requirements.txt`.

O formato é simples o bastante para caber num diagrama:

```
[ 8 bytes: N ][ N bytes de JSON                              ][ bytes dos tensores, colados ]
               {"wte.weight": {"dtype": "F32",
                               "shape": [50257, 768],
                               "data_offsets": [início, fim]}, ...}
```

O cabeçalho diz, para cada tensor, o tipo, o shape e o intervalo de bytes; ler um tensor é um `seek` e um `read`. Duas consequências práticas:

- **Abrir o arquivo não executa código.** O `.pth` do PyTorch é pickle, e a Sprint 5 já precisou de `weights_only=True` para não executar o que estivesse dentro. Safetensors não tem pickle nenhum.
- **Leitura sob demanda.** `SafetensorsFile` lê o cabeçalho na abertura e cada tensor só quando pedido. A carga copia tensor a tensor direto para o parâmetro de destino, e a memória extra é a de um tensor por vez (o maior é a tabela de tokens, 147 MB), e não a do arquivo inteiro.

**Os 48 MB a mais.** Os 124 439 808 pesos do GPT-2 small ocupam 475 MB em float32 (MB = 2²⁰ bytes, a convenção dos relatórios do projeto; é o `model.ckpt.data` que o livro baixa, mostrado como "498M" em unidades de 10⁶ bytes). O arquivo do Hugging Face tem 523 MB. A diferença são 12 tensores que não são pesos: a máscara causal de cada bloco, uma matriz 1 024 × 1 024 de float32 (4 MB cada), que a biblioteca transformers guarda junto. O `GPTModel` recria a máscara (é o buffer `mask` da Sprint 3), e a carga a ignora — depois de conferir que ela é a mesma (seção 3).

**Integridade e reprodutibilidade**, as mesmas preocupações do `src/corpus.py` das sprints anteriores ([`download.py`](../../src/pretrained/download.py)):

- cada tamanho aponta para um **commit** do repositório no Hugging Face, e não para `main`: se o arquivo for trocado lá, a URL continua devolvendo o mesmo;
- o tamanho e o **SHA-256** de cada arquivo estão fixados no código e são conferidos durante o download; um arquivo truncado ou diferente é apagado e a carga falha com a causa;
- o download vai para um `.part` e só é renomeado depois de conferido; o arquivo fica em `checkpoints/gpt2/<tamanho>/`, fora do controle de versão.

**São mesmo os pesos do livro?** Duas provas independentes (L1):

1. **A tabela de tokens impressa.** O livro imprime 24 valores de `wte` (o primeiro e os três últimos das três primeiras e das três últimas linhas, p. 162-163). Os 24 valores do arquivo, formatados como o NumPy formata um array float32 (o menor decimal que identifica o número, limitado a 8 casas), dão exatamente os impressos.
2. **O texto gerado.** Com os pesos carregados, seed 123, top-k 50 e temperatura 1,5, o modelo continua "Every effort moves you" com "toward finding an ideal new way to practice something!\n\nWhat makes us want to be on top of that?\n\n" — o texto da p. 167, caractere a caractere. Um único peso fora do lugar mudaria os logits e, com eles, o sorteio.

Um detalhe da primeira execução do relatório: um dos 24 valores "não conferia" (`-0.1363697` impresso, `-0.13636971` obtido). O erro era do critério, que comparava com 8 casas fixas; o NumPy imprime `-0.1363697` porque 7 casas já identificam aquele float32. Com o critério corrigido, as 71 comparações do relatório conferem.

---

## 2. A configuração que os pesos exigem

Os pesos só cabem num modelo com a mesma arquitetura. `pretrained_config(nome, drop_rate)` parte do `GPT2_CONFIGS` da Sprint 4 (exercício 4.2) e muda duas coisas (p. 164):

| Campo | GPT_CONFIG_124M (Sprint 4) | BOOK_MODEL_CONFIG (Sprint 5) | `pretrained_config` | Por quê |
| ----- | -------------------------- | ---------------------------- | ------------------- | ------- |
| `context_length` | 1 024 | 256 | **1 024** | `wpe` tem 1 024 linhas, uma por posição treinada |
| `qkv_bias` | False | False | **True** | a OpenAI usou bias nas projeções Q, K e V; o arquivo traz esses vetores |
| `drop_rate` | 0,1 | 0,1 | parâmetro | 0,1 na seção 5.5 (só gera texto, em `eval()`); 0,0 no fine-tuning do capítulo 6 |

O restante (`vocab_size` 50 257, `emb_dim`, `n_heads`, `n_layers`) vem do tamanho escolhido: 768/12/12 no small, 1 024/16/24 no medium, 1 280/20/36 no large, 1 600/25/48 no xl, exatamente o dicionário `model_configs` do livro (L1).

O bias de Q, K e V é a única peça de arquitetura que o GPT-2 tem e o padrão do projeto não tem. O livro observa que esses vetores não melhoram modelos modernos, mas, como a OpenAI os treinou, eles fazem parte dos pesos; sem eles, a atenção calcularia outras queries e keys (a P4 mede o efeito). Com `qkv_bias=True`, o modelo ganha 27 648 parâmetros (3 × 768 por bloco × 12) e chega a 163 037 184.

---

## 3. A correspondência: cada tensor no seu lugar

`gpt2_weight_map(n_layers)` é a tabela que diz, para cada parâmetro do `GPTModel`, de qual tensor do arquivo ele vem e o que precisa ser feito com ele. Para o bloco 0 e as peças globais ([`pesos.md`](../../experimentos/sprint06/resultados/pesos.md), P1):

| No arquivo (OpenAI) | Shape | Operação | No GPTModel (projeto) | Shape |
| ------------------- | ----- | -------- | --------------------- | ----- |
| `wte.weight` | (50 257, 768) | cópia | `embedding.token_embedding.table.weight` | (50 257, 768) |
| `wpe.weight` | (1 024, 768) | cópia | `embedding.positional_embedding.table.weight` | (1 024, 768) |
| `h.0.ln_1.weight` / `.bias` | (768,) | cópia | `trf_blocks.0.norm1.scale` / `.shift` | (768,) |
| `h.0.attn.c_attn.weight` | (768, 2 304) | terço 1, 2 ou 3; transposta | `trf_blocks.0.att.W_query` / `W_key` / `W_value` `.weight` | (768, 768) |
| `h.0.attn.c_attn.bias` | (2 304,) | terço 1, 2 ou 3 | `trf_blocks.0.att.W_query` / `W_key` / `W_value` `.bias` | (768,) |
| `h.0.attn.c_proj.weight` / `.bias` | (768, 768) / (768,) | transposta / cópia | `trf_blocks.0.att.out_proj.weight` / `.bias` | (768, 768) / (768,) |
| `h.0.ln_2.weight` / `.bias` | (768,) | cópia | `trf_blocks.0.norm2.scale` / `.shift` | (768,) |
| `h.0.mlp.c_fc.weight` / `.bias` | (768, 3 072) / (3 072,) | transposta / cópia | `trf_blocks.0.ff.layers.0.weight` / `.bias` | (3 072, 768) / (3 072,) |
| `h.0.mlp.c_proj.weight` / `.bias` | (3 072, 768) / (768,) | transposta / cópia | `trf_blocks.0.ff.layers.2.weight` / `.bias` | (768, 3 072) / (768,) |
| `ln_f.weight` / `.bias` | (768,) | cópia | `final_norm.scale` / `.shift` | (768,) |
| `wte.weight` (de novo) | (50 257, 768) | cópia | `out_head.weight` | (50 257, 768) |
| `h.0.attn.bias` | (1, 1, 1 024, 1 024) | ignorada | — (é a máscara causal) | — |

A tabela inteira tem 197 linhas — 2 embeddings, 16 parâmetros por bloco, 2 da norma final e a cabeça —, uma para cada parâmetro do `GPTModel`. Toda a "adivinhação" de que o livro fala (p. 166) se resume a quatro diferenças de convenção:

**1. Transposição.** O código original do GPT-2 faz as projeções com uma camada que guarda o peso como (entrada, saída), e o `nn.Linear` do PyTorch guarda (saída, entrada). Toda matriz de projeção chega transposta: por bloco, as três fatias do `c_attn`, a `c_proj` da atenção e as duas matrizes da FeedForward — 6 linhas por bloco, 72 na tabela. Nas matrizes retangulares, esquecer a transposição dá erro de shape. Na `c_proj` da atenção, que é quadrada (768 × 768), **não dá erro nenhum**: os números entram transpostos e o modelo simplesmente fica pior (P4).

**2. Q, K e V numa matriz só.** A OpenAI calcula as três projeções com uma multiplicação: `c_attn` tem 3 × 768 = 2 304 colunas, as primeiras 768 para a query, as seguintes para a key, as últimas para a value. A atenção da Sprint 3 tem três `Linear` separadas (`W_query`, `W_key`, `W_value`), então a matriz é cortada em três (`chunk(3, dim=-1)`) antes de transpor, e o bias também. A ordem importa e não é verificável pelo shape: os três pedaços têm o mesmo tamanho. Trocar Q com K, ou K com V, carrega sem erro (P4).

**3. Nomes.** `ln_1`, `ln_2` e `ln_f`, com `weight` e `bias`, são as `LayerNorm` próprias da Sprint 4, que chamam os mesmos parâmetros de `scale` e `shift`. `mlp.c_fc` e `mlp.c_proj` são as duas `Linear` da `FeedForward`, nos índices 0 e 2 do `Sequential` (a GELU, sem pesos, é o índice 1). O resto é tradução de nomes, e a tabela é o dicionário.

**4. A cabeça de saída.** O GPT-2 amarra a cabeça à tabela de tokens (weight tying, seção 4.6): não existe `out_head` no arquivo. O `GPTModel`, como o do livro, tem `tie_weights=False` por padrão, então a tabela é copiada para a cabeça e as duas viram parâmetros independentes — por isso o modelo carregado tem 163 M de parâmetros, e não 124 M. Com `tie_weights=True`, o `GPTModel` já compartilha a matriz, a linha da cabeça sai da tabela e não há cópia (o teste `test_weight_tying_carrega_a_tabela_uma_vez` cobre os dois casos).

**A máscara do arquivo.** As 12 matrizes `h.<i>.attn.bias` são triangulares inferiores com 1 onde a posição pode atender. A `causal_mask` da Sprint 3 usa a convenção oposta (`True` = bloqueado). A P1 confere que, negada uma das duas, as 12 máscaras do arquivo são idênticas à do projeto — a atenção causal que a Sprint 3 escreveu é a mesma que a OpenAI usou para treinar. Ela não é peso (nada nela é aprendido), e por isso a carga a ignora.

As contagens fecham: o arquivo tem 160 tensores, 148 pesos e 12 máscaras; dos pesos saem 124 439 808 valores, e entram no modelo 163 037 184 — a diferença, 38 597 376, é a tabela de tokens copiada para a cabeça.

---

## 4. Como se sabe que a carga está certa

`load_gpt2_weights(model, arquivo)` é o `load_weights_into_gpt` do livro, com quatro proteções a mais. Cada uma corresponde a um teste em [`test_pretrained.py`](../../tests/test_pretrained.py), que roda sem download, sobre um GPT-2 em miniatura exportado para o formato da OpenAI:

1. **Arquitetura conferida antes de copiar** (`check_compatibility`). Número de blocos, vocabulário, `emb_dim`, contexto e a presença do bias de Q/K/V são comparados com a configuração do modelo, e o erro diz a causa em termos de configuração. Carregar os pesos no modelo do capítulo 5 (`BOOK_MODEL_CONFIG`) falha com "context_length: arquivo 1024, modelo 256 / qkv_bias: o arquivo tem bias..." em vez de um shape solto.
2. **Shape conferido em cada linha**, depois do corte e da transposição — o `assign` do livro. É o que pega a transposição esquecida nas matrizes retangulares.
3. **Cobertura nos dois sentidos.** Todo parâmetro do modelo tem uma linha na tabela, e todo tensor do arquivo tem destino ou está na lista explícita de ignorados (as máscaras). Um parâmetro esquecido continuaria com o valor sorteado na construção, em silêncio; um tensor do arquivo sem destino indica que o modelo e o arquivo não são a mesma arquitetura.
4. **A ida e volta é a identidade.** `export_gpt2_weights` faz o caminho inverso (concatena Q, K e V, transpõe de volta). Exportar um modelo e carregar num modelo novo devolve os mesmos pesos e os mesmos logits. Um teste à parte monta um `c_attn` com os três terços reconhecíveis e confere que cada um vai para a projeção certa, transposto.

Duas diferenças deliberadas em relação ao livro:

- **`copy_` em vez de trocar o parâmetro.** O `assign` do livro cria um `nn.Parameter` novo para cada peso. Aqui os valores são copiados para dentro do parâmetro que já existe. O resultado numérico é o mesmo; a diferença é que referências ao parâmetro (um otimizador já criado, por exemplo) continuam válidas.
- **Carregar não consome o gerador global.** Criar o `GPTModel` sorteia pesos que a carga sobrescreve logo em seguida. `load_gpt2_from_file` guarda o estado do gerador antes e o devolve depois, como o `load_checkpoint` da Sprint 5. É isso que faz a cabeça de classificação do capítulo 6, sorteada depois da carga, sair com os mesmos números do livro ([Entregável 3](02-fine-tuning-classificacao.md), seção 3).

Por cima dessas garantias, os checkpoints do livro ([`test_book_checkpoints_ch6.py`](../../tests/test_book_checkpoints_ch6.py)) conferem o resultado de ponta a ponta com os pesos reais: os 24 valores de `wte`, o texto da p. 167, e as perdas do exercício 5.5 (seção 6).

---

## 5. Uso

```python
from src.pretrained import load_pretrained_gpt2
model = load_pretrained_gpt2("gpt2-small")      # baixa na 1ª vez; devolve o GPTModel em eval()
```

O código é o mesmo para os quatro tamanhos; só muda o nome (P5). Para quem precisa do arquivo ou da tabela: `download_gpt2(nome)` devolve o caminho, `SafetensorsFile(caminho)` lê os tensores pelo nome da OpenAI, e `gpt2_weight_map(n_layers)` devolve a tabela, linha a linha, com `source`, `target`, `qkv_part`, `transpose` e uma descrição da operação.

---

## 6. Pesos aleatórios × pré-treinados (P2 e exercício 5.5)

O enunciado pede a diferença entre usar um modelo com pesos inicializados aleatoriamente e um com pesos pré-treinados. A P2 compara **três estados da mesma arquitetura** (GPT-2 small): pesos sorteados (seed 123, sem treino), os pesos do treino do capítulo 5 (10 épocas sobre 90% do The Verdict, ~4 600 tokens, a reprodução da Sprint 5) e os pesos da OpenAI, sem nenhum ajuste. Os três são avaliados no treino e na validação do conto e num texto que nenhum deles viu: 400 mensagens de SMS legítimas (7 936 tokens).

| Pesos | Texto | Perda | Perplexidade | Acerto do próximo token |
| ----- | ----- | ----- | ------------ | ----------------------- |
| aleatórios | The Verdict, validação | 11,013 | 60 651 | 0,0% |
| aleatórios | SMS | 11,002 | 59 972 | 0,0% |
| treinados no conto | The Verdict, treino | 0,298 | 1,35 | 95,1% |
| treinados no conto | The Verdict, validação | 6,526 | 683 | 11,9% |
| treinados no conto | SMS | 9,688 | 16 129 | 2,9% |
| **pré-treinados** | The Verdict, treino | 3,755 | 43 | 31,4% |
| **pré-treinados** | The Verdict, validação | **3,560** | **35** | **31,8%** |
| **pré-treinados** | SMS | **4,942** | **140** | **21,4%** |

![Perda por texto e estado dos pesos](../../experimentos/sprint06/resultados/figuras/pesos-estados.png)

**Aleatório.** Perda ~11 em qualquer texto, a de quem espalha a probabilidade pelo vocabulário (ln 50 257 = 10,8, mais o excesso dos logits aleatórios que a Sprint 5 explicou). Nenhum acerto do próximo token. É o ponto de partida da Sprint 5.

**Treinado no conto.** O modelo decorou o conto: perda de treino 0,298 (perplexidade 1,35, 95% de acerto), mas 6,5 na validação e **9,7 em SMS** — pouco melhor que o aleatório. O que ele aprendeu é aquele texto, e não a língua: com 4 600 tokens, não há o que generalizar.

**Pré-treinado.** Sem ter sido ajustado ao conto, o modelo da OpenAI tem perda de validação **3,560** no conto, 3 nats abaixo do modelo que treinou nele — uma perplexidade 20 vezes menor (35 contra 683). Acerta o próximo token 32% das vezes, e as perdas de treino e de validação ficam próximas (3,755 e 3,560), sem o abismo da memorização. Em SMS, um registro bem diferente (abreviações, gírias), a perda sobe para 4,9, mas continua 4,7 nats abaixo da do modelo do conto. O exercício 5.5 do livro pede exatamente as duas primeiras perdas, e o projeto as reproduz (3,754749 e 3,559621, contra 3,754749 e 3,559618 no livro, L2).

O livro faz uma ressalva que vale aqui: não se sabe se o The Verdict, um texto de domínio público, estava no WebText. Se estava, a perda baixa no conto é em parte memória. O texto de SMS não tem essa ambiguidade, e a vantagem aparece do mesmo jeito.

**O texto gerado** mostra a mesma coisa sem números (25 tokens, gulosa):

| Contexto | Aleatórios | Treinados no conto | Pré-treinados |
| -------- | ---------- | ------------------ | ------------- |
| "Every effort moves you" | "arcity warrQu motivateYS Coreints kernel..." | "know, was one of the axioms he laid down across the Sevres and silver of an exquisitely appointed lun" | "forward. The first step is to understand the importance of your work. The second step is to understand the" |
| "Machine learning is" | "bounce bool pursuits slit!!popular Katie..." | "so that he chucked his pictures too? I haven't seen a single one in the house." | "a very powerful tool for learning about the world around us. It's a tool that can help us understand the world around us" |

Os pesos aleatórios produzem tokens sem relação entre si; os do conto recitam o conto qualquer que seja o contexto ("Machine learning is" vira a fala de um personagem); os pré-treinados continuam o assunto do contexto, em inglês correto. A gulosa ainda repete frases ("The meaning of life is not the same as the meaning of death." duas vezes), o mesmo vício que a Sprint 5 mediu: o pré-treino muda o que o modelo sabe, não a estratégia de decodificação.

---

## 7. O que cada parte dos pesos carrega (P3)

Se a carga associa cada tensor a uma peça da arquitetura, dá para perguntar quanto cada peça contribui. A P3 parte do modelo pré-treinado e devolve **uma** peça de cada vez ao valor de um modelo recém-criado (o sorteio da inicialização, ou scale 1 e shift 0 nas normas):

| Peça devolvida ao valor inicial | Perda: Verdict, validação | Perda: SMS |
| ------------------------------- | ------------------------- | ---------- |
| nenhuma (pré-treinado) | 3,560 | 4,942 |
| tabela de tokens | 8,161 (+4,60) | 8,619 (+3,68) |
| posições | 7,757 (+4,20) | 8,372 (+3,43) |
| bloco 0 | 7,835 (+4,28) | 8,535 (+3,59) |
| um dos blocos 1 a 10 | 3,649 a 3,809 (+0,09 a +0,25) | 5,015 a 5,087 (+0,07 a +0,15) |
| bloco 11 | 5,223 (+1,66) | 7,172 (+2,23) |
| as 24 normas dos blocos | 8,440 (+4,88) | 9,054 (+4,11) |
| norma final | 17,755 (+14,20) | 21,789 (+16,85) |
| cabeça de saída | 20,872 (+17,31) | 19,557 (+14,62) |

![Aumento da perda por peça](../../experimentos/sprint06/resultados/figuras/pesos-ablacao.png)

Três padrões:

- **As pontas da pilha são insubstituíveis; o meio é redundante.** Sortear de novo o bloco 0 custa tanto quanto perder a tabela de tokens (+4,3 nats); o bloco 11, +1,7 a +2,2; qualquer um dos blocos 1 a 10, só +0,1 a +0,25. O fluxo residual da Sprint 4 explica a tolerância: um bloco do meio só **soma** uma correção ao fluxo, e os outros onze continuam fazendo a sua parte. O bloco 0 é o primeiro a transformar os embeddings, e o 11 é o último antes da saída; nenhum outro bloco faz o papel deles.
- **As normas valem muito mais que o tamanho delas.** As 24 normas dos blocos têm 36 864 parâmetros (0,03% do modelo), e devolvê-las ao valor inicial custa +4,9 nats, mais que perder a tabela de tokens inteira. A norma final, 1 536 parâmetros, custa +14 a +17. Os `scale` e `shift` aprendidos definem a escala com que cada subcamada lê o fluxo residual; com scale 1, cada subcamada recebe vetores numa escala diferente da do treino, e a cabeça de saída, que lê o resultado da norma final, também.
- **A cabeça sorteada é o pior caso**: +17 nats, perda acima da do modelo inteiro aleatório. A cabeça certa é a tabela de tokens (weight tying); uma matriz aleatória ali transforma bons vetores em logits grandes e arbitrários — pior que uniformes.

Para o fine-tuning, o recado é o do capítulo 6: o conhecimento geral está espalhado pela pilha e concentrado nas pontas, e é seguro mexer só no topo.

---

## 8. Erros de correspondência (P4)

O livro diz que um erro na carga apareceria como texto incoerente (p. 166). A P4 faz a carga certa e, em seguida, introduz **um** erro de cada vez:

| Erro | Recusado na carga? | Perda: Verdict val. | Perda: SMS | Texto gerado (gulosa) ou mensagem |
| ---- | ------------------ | ------------------- | ---------- | --------------------------------- |
| nenhum | — | 3,560 | 4,942 | "Every effort moves you forward. The first step is to understand the importance of your work" |
| `c_proj` da atenção sem transpor | não | 7,381 | 7,839 | "Every effort moves you the the the the the..." |
| Q e K trocadas | não | 7,341 | 8,479 | "Every effort moves you, the the the the the..." |
| K e V trocadas | não | 9,874 | 10,969 | "Every effort moves you- [ [ [ [ [ [ . . . ." |
| bias de Q, K e V de fora | não | 4,576 | 6,024 | aspas repetidas |
| LayerNorms no valor inicial | não | 14,543 | 15,757 | caracteres quebrados |
| cabeça sorteada em vez da cópia de `wte` | não | 19,732 | 18,916 | "Every effort moves you rapes Fitzpatrickiverseiverse..." |
| `c_fc` da FeedForward sem transpor | **sim** | — | — | shape não bate em h.0.mlp.c_fc.weight: arquivo (768, 3072)... |
| um bloco a menos no arquivo | **sim** | — | — | n_layers: o arquivo tem 11 blocos, o modelo 12 |
| tensor a mais no arquivo | **sim** | — | — | tensores do arquivo sem destino no modelo: ['lm_head.weight'] |
| modelo com a configuração do capítulo 5 | **sim** | — | — | context_length: arquivo 1024, modelo 256 / qkv_bias: ... |

A conferência de shape (o `assign` do livro) e a de cobertura pegam os erros de **estrutura**: matriz retangular sem transpor, bloco faltando, tensor sobrando, configuração errada. Os erros de **conteúdo** passam todos: a `c_proj` da atenção é quadrada, Q, K e V têm o mesmo shape, um bias zerado tem o shape de um bias treinado. Nenhum deles impede o modelo de rodar; todos o estragam, e o mais leve, deixar de fora o bias de Q/K/V, já faz a gulosa degenerar em aspas repetidas. A frase do livro vale: o texto denuncia o erro. Por isso mesmo, a garantia de que a carga está certa não pode vir só de shapes: vem dos valores e do texto do livro reproduzidos (seção 1) e da ida e volta testada (seção 4).

---

## 9. Tamanho: small × medium (P5, exercício 5.6)

| Modelo | Blocos / emb_dim / cabeças | Parâmetros | Arquivo | Linhas da tabela | Perda: Verdict val. | Perda: SMS |
| ------ | -------------------------- | ---------- | ------- | ---------------- | ------------------- | ---------- |
| gpt2-small | 12 / 768 / 12 | 163 037 184 | 523 MB | 197 | 3,560 | 4,942 |
| gpt2-medium | 24 / 1 024 / 16 | 406 286 336 | 1 450 MB | 389 | 3,359 | 4,756 |

O código é o mesmo — `load_pretrained_gpt2("gpt2-medium")` —, e a tabela cresce de 197 para 389 linhas só porque há o dobro de blocos (4 + 16 · 24 + 1). O medium tem 2,5 vezes os parâmetros, gera cada token cerca de 2,5 vezes mais devagar (tempos em [`pesos.md`](../../experimentos/sprint06/resultados/pesos.md)) e tem perda 0,2 nat menor nos dois textos (perplexidade ~18% menor). A continuação gulosa de "Every effort moves you" muda de estilo ("forward, but you must be careful. You must not let your guard down.") e também repete frase. O medium é o modelo do capítulo 7 (fine-tuning por instruções), e o carregador do projeto já foi testado com ele.

---

## 10. Resumo

| Pergunta | Resposta |
| -------- | -------- |
| De onde vêm os pesos? | Da OpenAI, via Hugging Face em safetensors; são os mesmos do livro (24 valores impressos e o texto da p. 167 conferem) |
| Como cada parâmetro encontra o seu lugar? | Uma tabela de 197 linhas: nomes traduzidos, 72 transposições, Q/K/V cortadas do `c_attn`, a tabela de tokens copiada para a cabeça, as máscaras ignoradas |
| Como se sabe que a carga está certa? | Arquitetura e shapes conferidos, cobertura nos dois sentidos, ida e volta testada, e os números do livro reproduzidos com os pesos reais |
| O que os pesos pré-treinados mudam? | Perda de 11,0 para 3,6 no conto e 4,9 em SMS; o modelo treinado no próprio conto só chega a 6,5 nele e fica em 9,7 em SMS |
| Onde está o conhecimento? | Nas pontas da pilha (tabela de tokens, bloco 0, bloco 11) e nas normas; os blocos do meio são, um a um, redundantes |
| Um erro de carga aparece? | Os de estrutura, na hora; os de conteúdo (matriz quadrada sem transpor, Q/K trocadas, bias de fora), só no texto e na perda |
