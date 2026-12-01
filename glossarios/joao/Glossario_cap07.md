# Glossário — Capítulo 7: Fine-Tuning to Follow Instructions

João Antônio Sarturi Popp — Inteligência Artificial e Sistemas Inteligentes — UNOESC

---

## 1. Instruction Fine-Tuning

**Equivalente:** Ajuste fino por instruções (o livro também chama de *supervised instruction fine-tuning*).

**Definição:** Fine-tuning que treina o modelo pré-treinado num dataset de pares instrução–resposta, pra ele seguir instruções em linguagem natural e gerar a resposta desejada (figura 7.2). O ponto de partida do livro: o modelo pré-treinado sabe completar texto (terminar frases, escrever parágrafos a partir de um fragmento), mas costuma se perder em pedidos como "corrija a gramática deste texto" ou "passe este texto pra voz passiva".

**Função:** É o passo 9 da figura 7.1 e, segundo o livro, uma das principais técnicas por trás de chatbots, assistentes pessoais e outras tarefas conversacionais. O processo tem 9 passos em 3 estágios (figura 7.3): preparar o dataset (baixar e formatar, montar os batches, criar os data loaders), fazer o fine-tuning (carregar o modelo pré-treinado, treinar, olhar a loss) e avaliar (extrair as respostas, avaliação qualitativa e nota das respostas).

**Relação:** No cap. 6 o livro já comparava com o classification fine-tuning: instruction é mais versátil, mas pede mais dado e mais computação. Diferente do cap. 6, aqui a arquitetura não muda: o modelo continua prevendo o próximo token com a `out_head` de 50.257 saídas, e o treino reaproveita a `calc_loss_loader` e a `train_model_simple` do cap. 5 (termo 2). O livro diz que preparar o dataset é um aspecto-chave e que boa parte do resto é igual ao pré-treino. Depois do instruction fine-tuning, o livro cita um passo opcional, o *preference fine-tuning*, pra adaptar o modelo a preferências específicas de usuários, mas não implementa.

**Exemplo:** Instrução de `val_data[0]`: "Convert the active sentence to passive: 'The chef cooks the meal every day.'". Antes do fine-tuning, o modelo cria uma seção "### Response:", mas só repete a frase original e um pedaço da instrução. Depois de 2 épocas: "The meal is cooked every day by the chef."

---

## 2. Supervised Fine-Tuning

**Equivalente:** Ajuste fino supervisionado.

**Definição:** Fine-tuning com dados rotulados, em que a resposta certa de cada exemplo vem junto com ele. O livro usa o termo no cap. 7: chama o processo de *supervised instruction fine-tuning* e diz que preparar o dataset é um aspecto-chave do *supervised fine-tuning process*. No cap. 6, a seção 6.7 já se chamava "Fine-tuning the model on supervised data".

**Função:** Separa o fine-tuning do pré-treino. No cap. 1, o pré-treino era *self-supervised*: o rótulo (a próxima palavra) sai do próprio texto, sem ninguém rotular. No fine-tuning, o modelo é treinado num dataset rotulado: a classe da mensagem no cap. 6, a resposta da instrução aqui.

**Relação:** No cap. 7 o treino usa as mesmas funções do pré-treino do cap. 5, `calc_loss_loader` e `train_model_simple`; o que muda são os dados. O modelo ajustado é salvo como `gpt2-medium355M-sft.pth`. O exercício 7.4 propõe fazer o fine-tuning com LoRA (apêndice E); pelo apêndice C, fica uns 28% mais rápido numa GPU L4, com nota parecida (perto de 50).

**Exemplo:** O treino do capítulo (listagem 7.8): AdamW com `lr=0.00005` e `weight_decay=0.1`, 2 épocas, `eval_freq=5`, `eval_iter=5` e `start_context=format_input(val_data[0])`. Antes de treinar, com 5 batches: loss de treino 3,826 e de validação 3,762. A primeira avaliação dá 2,637 e 2,626, e a última, no passo 230, 0,300 e 0,657. Levou 0,87 min numa A100; a tabela do livro dá 15,78 min em CPU (MacBook Air M3) pro 355M e 5,74 min pro 124M. O autor diz que uma terceira época não é essencial e pode até aumentar o overfitting.

---

## 3. Instruction Dataset

**Equivalente:** Dataset de instruções.

**Definição:** Dataset de pares instrução–resposta. O do capítulo foi criado pro livro: 1.100 entradas num JSON de 204 KB (`instruction-data.json`). Cada entrada é um dicionário com `'instruction'` (o pedido), `'input'` (o texto sobre o qual o pedido age, que pode vir vazio) e `'output'` (a resposta esperada).

**Função:** É o rótulo do instruction fine-tuning: o modelo aprende a gerar o `output` a partir de `instruction` + `input`. Antes de virar token, cada entrada é formatada num prompt style (termo 4).

**Relação:** A divisão é 85% treino, 10% teste e 5% validação. O teste fica fora do treino e é usado na extração e na avaliação das respostas (termos 10 e 11). O livro aponta outros datasets públicos no apêndice B, e o exercício 7.3 propõe o do Alpaca, de Stanford: 52.002 entradas, umas 50 vezes mais e quase todas mais longas, com recomendação de usar GPU e, se faltar memória, diminuir o `batch_size` ou o `allowed_max_length`.

**Exemplo:** `data[50]`: instruction "Identify the correct spelling of the following word.", input "Ocassion", output "The correct spelling is 'Occasion.'". `data[999]`: instruction "What is an antonym of 'complicated'?", input vazio. Divisão: 935 de treino, 55 de validação e 110 de teste.

---

## 4. Prompt Style (Alpaca e Phi-3)

**Equivalente:** Estilo de prompt (o formato do template).

**Definição:** O formato de texto em que cada entrada do dataset é montada antes de ir pro modelo. O livro mostra dois (figura 7.4): o do Alpaca, com uma frase de abertura fixa ("Below is an instruction that describes a task...") e as seções `### Instruction:`, `### Input:` e `### Response:`, e o do Phi-3, da Microsoft, mais simples, com os marcadores `<|user|>` e `<|assistant|>`.

**Função:** Dá ao modelo uma estrutura fixa pra separar o pedido da resposta. O capítulo usa o Alpaca, que o livro chama de um dos mais populares, em boa parte por ter ajudado a definir a abordagem original de fine-tuning; o Alpaca foi um dos primeiros LLMs a detalhar publicamente o seu processo de instruction fine-tuning.

**Relação:** A `format_input(entry)` (listagem 7.2) monta a abertura + `\n\n### Instruction:\n` + a instrução, e só acrescenta `\n\n### Input:\n` + o input quando ele não está vazio. A resposta (`\n\n### Response:\n` + output) é colada na `InstructionDataset` (termo 5). Na geração, o modelo recebe só o `format_input`, e é ele que escreve o "### Response:" e a resposta; por isso a extração (termo 10) tira esse cabeçalho. Exercício 7.1: treinar com o estilo Phi-3; pelo apêndice C, o treino fica uns 17% mais rápido, porque as entradas ficam mais curtas, e a nota fica perto de 50, na mesma faixa do Alpaca.

**Exemplo:** `data[999]` formatada não tem a seção `### Input:`: vai direto da instrução ("What is an antonym of 'complicated'?") pro `### Response:` com "An antonym of 'complicated' is 'simple'.".

---

## 5. InstructionDataset

**Equivalente:** N/A — nome próprio (classe do livro; em português, "dataset de instruções").

**Definição:** A classe `Dataset` do capítulo (listagem 7.4). No `__init__`, pra cada entrada, monta o texto completo, `format_input(entry)` + `"\n\n### Response:\n"` + o output, e já tokeniza (pré-tokeniza), como o `SpamDataset` do cap. 6. O `__getitem__` devolve só a lista de token IDs daquela entrada.

**Função:** Faz os passos 2.1 (aplicar o template) e 2.2 (tokenizar) da figura 7.6.

**Relação:** Diferente do `SpamDataset`, não completa nem trunca: cada exemplo sai do tamanho natural, e quem iguala os tamanhos é a collate function, batch por batch (termo 6). Também não devolve alvo: ele é criado na collate, deslocando a entrada.

**Exemplo:** Todo exemplo começa com os mesmos token IDs, `[21106, 318, 281, 12064, 326, 8477, 257, 4876, 13, ...]` (figura 7.7), que são a frase de abertura do template.

---

## 6. Custom Collate Function

**Equivalente:** Função de agrupamento personalizada (no código, `custom_collate_fn`).

**Definição:** Collate function é a função que recebe uma lista de exemplos individuais e junta num batch só, pronto pro modelo. No cap. 6, o `DataLoader` usava a collate padrão do PyTorch; aqui o livro escreve a própria (listagem 7.5) e passa pro `DataLoader` em `collate_fn`.

**Função:** Faz os passos 2.3 a 2.5 da figura 7.6. (2.3) Completa os exemplos com 50256 só até o maior do batch, não do dataset inteiro, o que reduz padding desnecessário e deixa cada batch ter um tamanho (figura 7.8). (2.4) Cria os alvos: a entrada deslocada uma posição, sem o primeiro token e com um 50256 a mais no fim (figura 7.10). (2.5) Troca por −100 todos os 50256 do alvo menos o primeiro (termo 7).

**Relação:** No cap. 6 todo exemplo ia até o tamanho do maior do treino (120) e o alvo era um rótulo; aqui o tamanho muda por batch e o alvo é a sequência deslocada, como os pares entrada-alvo do cap. 2. No código, cada exemplo ganha um 50256 a mais antes de ser completado, e depois `inputs = torch.tensor(padded[:-1])` e `targets = torch.tensor(padded[1:])`. O `allowed_max_length` corta os exemplos se precisar (o livro usa 1.024, o contexto do GPT-2). A collate já manda os tensores pro `device`; segundo o livro, isso tira a transferência de dentro do loop de treino e evita travar a GPU. Pra fixar `device` e `allowed_max_length`, o livro usa o `partial` do `functools`. A versão final sai em três passos: `custom_collate_draft_1` (só entradas), `custom_collate_draft_2` (entradas e alvos) e `custom_collate_fn`.

**Exemplo:** Batch com `[0, 1, 2, 3, 4]`, `[5, 6]` e `[7, 8, 9]`: as entradas viram `[[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]` e os alvos, `[[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]`. No dataset real, os batches de treino saem com shapes como `[8, 61]`, `[8, 76]` e `[8, 73]`.

---

## 7. ignore_index (−100)

**Equivalente:** Índice ignorado.

**Definição:** Valor de alvo que a `cross_entropy` do PyTorch pula. O padrão da função é `ignore_index=-100`, então todo alvo igual a −100 fica fora do cálculo da loss.

**Função:** Impede que o padding dos alvos entre na loss, pra só dado com significado ensinar o modelo. Mas o primeiro 50256 de cada alvo fica: com ele o modelo aprende a gerar o `<|endoftext|>` quando termina a resposta, o que serve de sinal de que a resposta acabou (figura 7.12).

**Relação:** A geração com `eos_id=50256` (termo 10) depende desse 50256 que ficou. O livro avisa que trocar o −100 por um ID que não seja uma classe válida (no exemplo, nem 0 nem 1) dá erro. O mesmo −100 serve pra mascarar a instrução (termo 8).

**Exemplo:** Com `logits_1 = [[-1.0, 1.0], [-0.5, 1.5]]` e alvos `[0, 1]`, a loss é 1,1269. Com uma terceira linha `[-0.5, 1.5]` e alvo 1, cai pra 0,7936. Trocando o terceiro alvo por −100, volta a 1,1269 (`loss_1 == loss_3` dá `True`): a terceira linha foi ignorada.

---

## 8. Instruction Masking

**Equivalente:** Mascaramento da instrução.

**Definição:** Trocar por −100, no alvo, também os token IDs da instrução (e do input), e não só os do padding, pra loss ser calculada só nos tokens da resposta (figura 7.13).

**Função:** Segundo o livro, é uma prática comum: o modelo foca em gerar respostas certas em vez de decorar as instruções, o que pode ajudar a reduzir overfitting.

**Relação:** Usa o mesmo `ignore_index` (termo 7). O livro diz que os pesquisadores estão divididos sobre se mascarar sempre ajuda, e cita o artigo de Shi et al. (2024), "Instruction Tuning With Loss Over Instructions", que mostrou benefício em não mascarar. Por isso o capítulo não mascara e deixa como exercício (7.2). Pelo apêndice C, o modelo treinado com a máscara fica um pouco pior, uns 4 pontos na nota do Llama 3 (termo 12), o que bate com o artigo.

**Exemplo:** Na figura 7.13, o alvo fica `[-100, -100, -100, -100, -100, ..., 13, 50256]`: tudo que é instrução vira −100, e só a resposta "Great results were achieved by the team." e o `<|endoftext|>` contam na loss.

---

## 9. GPT-2 Medium (355M)

**Equivalente:** GPT-2 médio, de 355 milhões de parâmetros.

**Definição:** O modelo pré-treinado do capítulo, carregado com o mesmo código das seções 5.5 e 6.4, trocando `"gpt2-small (124M)"` por `"gpt2-medium (355M)"` (`emb_dim` 1.024, 24 blocks e 16 cabeças). O download tem uns 1,42 GB, cerca de três vezes o do small.

**Função:** O livro troca o 124M pelo 355M porque o menor tem capacidade limitada demais pra um resultado satisfatório: modelos pequenos não conseguem aprender e reter os padrões complexos que seguir instrução com qualidade exige.

**Relação:** Faz o papel dos pesos pré-treinados do cap. 6, só que sem trocar a cabeça. O quadro "Dealing with hardware limitations" deixa voltar pro 124M se o hardware não aguentar, ou usar GPU.

**Exemplo:** Teste antes do fine-tuning, com o `generate` do cap. 5 (`max_new_tokens=35`, `eos_id=50256`) na instrução de voz passiva de `val_data[0]`: a resposta repete "The chef cooks the meal every day." e começa outro "### Instruction:".

---

## 10. Response Extraction

**Equivalente:** Extração das respostas.

**Definição:** Separar, do texto gerado, só a resposta do modelo. Como o `generate` devolve entrada e saída juntas (o que era útil quando o modelo só completava texto), o livro corta o tamanho da entrada do começo e tira o cabeçalho: `generated_text[len(input_text):].replace("### Response:", "").strip()`.

**Função:** É o passo 7 da figura 7.3 e prepara a avaliação. A listagem 7.9 gera a resposta de cada uma das 110 entradas de teste com `max_new_tokens=256` e `eos_id=50256`, guarda em `"model_response"` e salva tudo em `instruction-data-with-response.json`, pra dar pra avaliar em outra sessão.

**Relação:** O `eos_id=50256` faz a geração parar no fim da resposta, graças ao 50256 que a collate manteve no alvo (termo 7). O teste é dado que não entrou no treino. Depois da extração, o modelo é salvo como `gpt2-medium355M-sft.pth`.

**Exemplo:** As três primeiras do teste. Símile pra "The car is very fast.": esperado "as fast as lightning", modelo "as fast as a bullet". Nuvem de tempestade: esperado "cumulonimbus", modelo "cumulus cloud", que o livro chama de perto mas não exato. Autor de "Pride and Prejudice": esperado "Jane Austen.", modelo "The author of 'Pride and Prejudice' is Jane Austen.". Gerar as 110 leva cerca de 1 minuto numa A100 e 6 num M3.

---

## 11. Response Evaluation

**Equivalente:** Avaliação das respostas.

**Definição:** Medir a qualidade das respostas do modelo ajustado por instruções. O livro frisa que não é tão direto quanto no cap. 6, em que bastava a porcentagem de rótulos certos, e cita três tipos de avaliação usados na prática: benchmarks de resposta curta e múltipla escolha, como o MMLU, que testam conhecimento geral; comparação por preferência humana contra outros LLMs, como o LMSYS chatbot arena; e benchmarks conversacionais automáticos, em que outro LLM (como o GPT-4) avalia as respostas, como o AlpacaEval.

**Função:** Transformar "as respostas parecem boas" num número. Como o interesse é o desempenho conversacional (entender contexto, nuance e intenção; dar respostas relevantes e coerentes), e não só acertar múltipla escolha, o livro considera mais relevantes a avaliação humana e as métricas automáticas. A humana é trabalhosa, então ele segue uma abordagem inspirada no AlpacaEval: outro LLM dá nota de 0 a 100 a cada resposta do nosso teste, com a resposta do dataset como referência.

**Relação:** É o passo 9 da figura 7.3, depois da extração (termo 10) e da avaliação qualitativa das três primeiras respostas (passo 8). O avaliador e o código estão no termo 12.

**Exemplo:** Notas das três primeiras: 85 pra "as fast as a bullet" (símile correto, só menos vívido que "lightning"), 40 pra "cumulus" (tipo de nuvem errado) e 95 pra resposta da Jane Austen (certa, só um pouco redundante). Média nas 110 do teste: 50,32. Como referência, o livro dá 58,51 pro Llama 3 8B base, sem fine-tuning nenhum, e 82,6 pro Llama 3 8B instruct, no mesmo teste.

---

## 12. query_model e generate_model_scores

**Equivalente:** N/A — nome próprio (funções do livro; em português, "consultar modelo" e "gerar notas do modelo").

**Definição:** As duas funções da avaliação automática. A `query_model` (listagem 7.10) manda um prompt pro Llama 3 rodando no Ollama, pela API REST local (`http://localhost:11434/api/chat`), e junta a resposta. A `generate_model_scores` (listagem 7.11) monta, pra cada entrada, um prompt com a entrada formatada, a resposta correta e a resposta do modelo, pede uma nota de 0 a 100 e termina com "Respond with the integer number only.", pra receber só o número.

**Função:** Dar nota às 110 respostas sem ler uma por uma. Cada resposta do avaliador passa por `int(...)`; se não converter, a função imprime um aviso e pula a entrada. A média das notas é o número de desempenho do modelo.

**Relação:** O Ollama é um aplicativo pra rodar LLMs no notebook, em cima da biblioteca llama.cpp (C/C++); só faz inferência, não treina nem ajusta modelo. O `llama3` é o Llama 3 de 8 bilhões de parâmetros, da Meta, já ajustado por instruções: 4,7 GB de download e uns 16 GB de RAM. Pra máquina com menos RAM, o livro sugere o phi3, de 3,8 bilhões (uns 8 GB). As opções `"seed": 123`, `"temperature": 0` e `"num_ctx": 2048` buscam respostas determinísticas, mas o livro avisa que o Ollama não é totalmente determinístico entre sistemas operacionais e sugere repetir a avaliação e tirar a média. O Ollama precisa estar rodando (`ollama serve` ou o aplicativo), e a `check_if_running` confere isso com o `psutil`.

**Exemplo:** `scores = generate_model_scores(test_data, "model_response")` dá `Number of scores: 110 of 110` e `Average score: 50.32`, em cerca de 1 minuto num M3. Pra melhorar a nota, o livro sugere ajustar hiperparâmetros (learning rate, batch size, épocas), aumentar ou diversificar o dataset, testar outros prompts ou formatos de instrução e usar um modelo pré-treinado maior.