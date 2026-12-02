# Glossário - Capítulo 7: Fine-Tuning to Follow Instructions
---

## 1. Instruction Fine-Tuning (ajuste fino por instruções)

Continuar o treino de um modelo pré-treinado num conjunto de pares instrução e resposta, para que ele passe a fazer o que o texto de entrada pede em vez de só continuá-lo.

O modelo pré-treinado do capítulo 5 completa texto: recebe um trecho e escreve o que provavelmente vem depois. Isso não é o mesmo que atender a um pedido como "Fix the grammar in this text" (p. 205). O fine-tuning por instruções ensina esse comportamento mostrando ao modelo centenas de pedidos, cada um seguido da resposta certa. Como as respostas são escritas de antemão, o livro também o chama de supervised instruction fine-tuning (p. 205), e daí vem o "sft" no nome do arquivo salvo no fim do capítulo (p. 238). É o passo 9 da figura 7.1 e a segunda forma de fine-tuning do livro, ao lado da classificação do capítulo 6: lá a saída era uma entre duas classes; aqui é texto livre, e o modelo mantém as 50 257 saídas do vocabulário. É a técnica por trás de chatbots e assistentes pessoais (p. 204).

Antes do ajuste, o GPT-2 medium recebe a instrução "Convert the active sentence to passive: 'The chef cooks the meal every day.'" e devolve um "### Response:" seguido da mesma frase na voz ativa e de um pedaço repetido da instrução (p. 228-229). Depois de 2 épocas, responde "The meal is cooked every day by the chef." (p. 232).

---

## 2. Instruction Dataset (conjunto de dados de instruções)

Uma coleção de exemplos em que cada um traz um pedido escrito em linguagem natural e a resposta que se espera do modelo.

O livro usa um arquivo JSON de 204 KB, feito para o livro, com 1 100 entradas (p. 207). Cada entrada é um dicionário com três campos: 'instruction', o pedido; 'input', um complemento opcional, que pode vir vazio; e 'output', a resposta de referência (p. 208). Ao contrário do capítulo 6, a resposta não sai de um conjunto fixo de classes: é uma frase, e duas respostas certas podem ser escritas de jeitos diferentes, o que complica a avaliação (verbete 13). A divisão é 85% para treino, 10% para teste e 5% para validação, e o código corta as fatias na ordem do arquivo, sem embaralhar: 935, 110 e 55 entradas (p. 210). O exercício 7.3 sugere trocar esse arquivo pelo dataset Alpaca, de Stanford, com 52 002 entradas, cerca de 50 vezes maior (p. 233).

data[50] tem a instrução "Identify the correct spelling of the following word.", o input "Ocassion" e o output "The correct spelling is 'Occasion.'"; data[999] tem o input vazio: "What is an antonym of 'complicated'?" (p. 208). No projeto, 775 das 1 100 entradas vêm com o input vazio.

---

## 3. Prompt Style (estilo de prompt)

O molde de texto em que cada entrada do dataset é encaixada antes de ser tokenizada: que frases fixas vão antes, como a instrução é marcada e onde começa a resposta.

O modelo não recebe o dicionário, recebe uma sequência de tokens, e o estilo define como os três campos viram texto corrido. A figura 7.4 (p. 208) compara dois. O Alpaca usa um preâmbulo ("Below is an instruction that describes a task. Write a response that appropriately completes the request.") e seções marcadas com "### Instruction:", "### Input:" e "### Response:". O Phi-3, da Microsoft, é mais enxuto, com os marcadores <|user|> e <|assistant|>. O livro fica com o Alpaca por ser um dos mais populares e por ter ajudado a definir a abordagem original (p. 209). A função format_input monta o preâmbulo, a instrução e o input, e pula a seção "### Input:" quando o campo está vazio (p. 210); a resposta é acrescentada à parte, porque na hora de usar o modelo é ele quem tem que escrevê-la. O molde do treino precisa ser o mesmo da inferência: é o "### Response:" no fim do prompt que avisa ao modelo que chegou a vez dele. O exercício 7.1 propõe treinar com o Phi-3 e comparar.

Para data[50], o texto completo fica: o preâmbulo, "### Instruction:" com a instrução, "### Input:" com "Ocassion" e "### Response:" com "The correct spelling is 'Occasion.'" (p. 209). No projeto, o preâmbulo sozinho ocupa 18 tokens e se repete igual nas 1 100 entradas.

---

## 4. Collate Function (função de collate)

A função que o DataLoader chama para juntar uma lista de exemplos soltos num único lote, em forma de tensor.

No capítulo 6, o DataLoader usava o collate padrão do PyTorch, que só empilha os exemplos (p. 211), e isso bastava porque o SpamDataset já entregava todas as mensagens completadas até o mesmo tamanho. Aqui o InstructionDataset só formata e tokeniza cada entrada (p. 212-213), e os exemplos saem com tamanhos diferentes; completar, montar os alvos e mascarar fica com uma collate própria, a custom_collate_fn (listing 7.5, p. 220). Ela faz os passos 2.3 a 2.5 da figura 7.6: padding (verbete 5), alvos deslocados (verbete 6) e troca do padding extra por -100 (verbete 8). Também corta as sequências em allowed_max_length, posto em 1 024, o contexto do GPT-2, e já move os tensores para o device, o que tira essa transferência de dentro do laço de treino (p. 224). Como o DataLoader passa só o lote para a função, os outros argumentos são fixados antes com functools.partial (p. 224).

Aplicada às entradas de teste [0, 1, 2, 3, 4], [5, 6] e [7, 8, 9], a custom_collate_fn devolve as entradas [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]] e os alvos [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]] (p. 220-221).

---

## 5. Per-Batch Padding (padding por lote)

Completar cada sequência só até a maior sequência do seu próprio lote, e não até a maior do conjunto inteiro.

No capítulo 6, todas as mensagens eram completadas até a maior do treino, de 120 tokens. Aqui a custom_collate_fn mede a maior sequência de cada lote e completa só até ela, de modo que lotes diferentes saem com larguras diferentes (figura 7.8, p. 214). Isso evita processar posições que só têm preenchimento: um lote de instruções curtas não paga pela instrução mais longa do conjunto. O token de preenchimento é o mesmo <|endoftext|>, de ID 50256, acrescentado direto à lista de IDs, sem passar pelo texto (p. 214). Dá para fazer isso aqui porque, ao contrário do classificador, nada depende de a última posição cair num lugar fixo: a perda é calculada em todas as posições, e o padding extra sai da conta pelo -100 (verbete 8).

O train_loader do livro produz lotes de shape (8, 61), (8, 76), (8, 73) e assim por diante (p. 225-226). No projeto, refazendo o embaralhamento com a semente 123 (o primeiro lote sai com 61 tokens, como no livro), os 116 lotes de uma época somam 52 335 tokens de verdade; o padding por lote acrescenta 12 745 posições, e completar tudo até a maior sequência do treino, de 91 tokens, acrescentaria 32 113.

---

## 6. Target Token IDs (IDs-alvo)

A sequência que o modelo deve prever em cada posição: a própria entrada adiantada em um token, como no pré-treino.

O fine-tuning por instruções não troca a tarefa do modelo. Ele continua prevendo o próximo token em todas as posições, como no capítulo 5; o que muda é o texto, que agora sempre tem o formato de instrução seguida de resposta. Os alvos saem de dentro da collate: cada sequência ganha um 50256 no fim, é completada até a largura do lote mais um, e então a entrada é padded[:-1] e o alvo, padded[1:] (p. 217-218). Por isso o alvo nunca tem o primeiro token da entrada e sempre termina num 50256 (figura 7.10, p. 217). Esse 50256 acrescentado é o que ensina o modelo a terminar a resposta (verbete 7).

Para a entrada [0, 1, 2, 3, 4], o alvo é [1, 2, 3, 4, 50256]; para [5, 6], completada até [5, 6, 50256, 50256, 50256], o alvo é [6, 50256, 50256, 50256, 50256] (figura 7.10, p. 217).

---

## 7. End-of-Text Token as Stop Signal (o <|endoftext|> como sinal de parada)

O primeiro 50256 depois da resposta, mantido nos alvos para que o modelo aprenda a encerrar a resposta.

O mesmo ID tem dois papéis no capítulo. Os 50256 que só preenchem o lote não dizem nada e saem da perda. O primeiro, logo depois da resposta, fica nos alvos (figura 7.12, p. 219): é com ele que o modelo aprende quando parar de escrever (p. 218). Na geração, a função generate do capítulo 5 recebe eos_id=50256 e interrompe o laço quando o modelo escolhe esse token (p. 228). Sem ele, o modelo não teria como indicar que a resposta acabou, e a geração só pararia no limite de max_new_tokens.

Nas amostras impressas durante o treino, a resposta termina em "The meal is cooked every day by the chef.<|endoftext|>", e depois dele o texto segue com uma instrução nova, "The following is an instruction that describes a task..." (p. 232). O modelo já aprendeu a emitir o token de fim, mas a amostra do train_model_simple é gerada sem eos_id e não para nele.

---

## 8. ignore_index (-100)

O valor de alvo que a cross-entropy do PyTorch pula: posições com alvo -100 não entram na perda nem na média.

O padrão de torch.nn.functional.cross_entropy é ignore_index=-100 (p. 222), e a custom_collate_fn aproveita isso trocando por -100 todos os 50256 dos alvos menos o primeiro (listing 7.5, p. 220). Sem essa troca, o modelo gastaria parte do treino aprendendo a prever padding depois de padding, e uma sequência curta pesaria mais ou menos na perda conforme o lote em que caísse. No capítulo 6 o problema não existia, porque só a última posição entrava na perda (p. 218). O -100 não é um token, é um sinal combinado com a função: no exemplo do livro, trocá-lo por um ID que não seja 0 nem 1, as únicas classes, dá erro (p. 222).

O exemplo do livro (p. 221-222): os logits [[-1.0, 1.0], [-0.5, 1.5]] contra os alvos [0, 1] dão perda 1.1269. Acrescentando um terceiro logit [-0.5, 1.5] com alvo 1, a perda cai para 0.7936. Com o terceiro alvo trocado por -100, ela volta a 1.1269, e loss_1 == loss_3 dá True.

---

## 9. Instruction Masking (mascaramento da instrução)

Trocar por -100 também os alvos que pertencem ao prompt, para que a perda cubra só a resposta e o <|endoftext|> final.

Sem a máscara, o modelo é treinado para prever todos os tokens da sequência, inclusive o preâmbulo e a instrução, que ele nunca vai precisar gerar. Com ela, a perda só cobre a resposta, e a ideia é que o modelo se concentre em responder bem em vez de decorar instruções, o que pode reduzir o sobreajuste (figura 7.13, p. 222). O livro não aplica a máscara e registra que a questão está em aberto: o artigo de Shi et al. (2024), "Instruction Tuning With Loss Over Instructions", mostrou que não mascarar melhora o desempenho (p. 223). O exercício 7.2 propõe implementar e comparar. A máscara só muda os alvos: a entrada continua com o prompt inteiro, porque o modelo precisa lê-lo para responder.

No projeto, a opção é o mask_prompt do InstructionConfig. Nas 935 entradas de treino, o prompt tem em média 38.3 tokens e a resposta, contando o "### Response:", 18.1: com a máscara, a perda passaria a cobrir cerca de um terço dos tokens, e os 18 do preâmbulo, iguais em todas as entradas, deixariam de contar.

---

## 10. GPT-2 Medium (355M)

A versão de 355 milhões de parâmetros do GPT-2, usada como ponto de partida no capítulo 7 no lugar do small, de 124 milhões.

O livro troca de modelo porque o small não tem capacidade para aprender e reter os padrões que seguir instruções com qualidade exige (p. 226-227). O código de carga é o mesmo das seções 5.5 e 6.4, mudando só a configuração: emb_dim 1 024, 24 camadas e 16 cabeças, contra 768, 12 e 12 do small (listing 7.7, p. 227). Os pesos ocupam cerca de 1.42 GB, três vezes o small (p. 227), e o drop_rate fica em 0.0. Outra diferença para o capítulo 6 é que nada é congelado: o treino atualiza todos os pesos. Para quem tiver pouco hardware, o livro sugere voltar ao small (p. 230).

Na tabela da p. 231, as 2 épocas do medium levam 15.78 minutos num MacBook Air M3 (CPU), 1.83 numa GPU L4 e 0.86 numa A100; as do small, 5.74, 0.69 e 0.39. No projeto, como a cabeça de saída não divide pesos com a embedding de tokens, o modelo tem 406 286 336 parâmetros, e todos treinam; os 355 milhões do nome são os 354 823 168 que sobram sem a cabeça. No capítulo 6, o treino mexia em 7 090 946.

---

## 11. Instruction Fine-Tuning Loss (perda do fine-tuning por instruções)

A cross-entropy média da previsão do próximo token, calculada sobre as posições do lote cujo alvo não é -100.

É a mesma perda do pré-treino, e por isso o capítulo reaproveita sem mudança o calc_loss_loader e o train_model_simple do capítulo 5 (p. 230): todo o trabalho novo ficou na preparação dos dados. O treino usa AdamW com taxa de aprendizado 0.00005 e weight decay 0.1, 2 épocas, avaliação a cada 5 passos e, como amostra, a resposta à primeira instrução da validação (listing 7.8, p. 231). O livro não passa da segunda época porque o modelo já aprendeu bem nelas, e treinar mais poderia aumentar o sobreajuste (p. 232). A perda mostra que o modelo está aprendendo, mas não diz se as respostas estão certas; para isso servem a extração e a avaliação das seções 7.7 e 7.8 (p. 233).

Antes do treino, sobre 5 lotes, as perdas são 3.826 (treino) e 3.762 (validação) (p. 230). Depois do primeiro passo já valem 2.637 e 2.626; no passo 115, 0.520 e 0.665; e no passo 230, o último registrado, 0.300 e 0.657. O treino leva 0.87 minuto numa A100 (p. 231-232). Nos valores impressos da segunda época, a perda de treino cai de 0.520 para 0.300, enquanto a de validação fica entre 0.657 e 0.685.

---

## 12. Response Extraction (extração da resposta)

Separar, do texto que a generate devolve, só a parte que o modelo escreveu.

A generate do capítulo 5 devolve a entrada e a continuação juntas, o que fazia sentido para um modelo que completa texto, mas na avaliação só interessa a resposta (p. 228). O livro corta o texto gerado no comprimento do prompt, com generated_text[len(input_text):], tira o "### Response:" com .replace e os espaços das pontas com .strip() (p. 234-235). Cada resposta é gerada com no máximo 256 tokens novos e eos_id=50256. As 110 respostas do teste são guardadas no próprio dicionário de cada entrada, no campo 'model_response', e salvas em instruction-data-with-response.json, para a avaliação poder rodar numa sessão separada (p. 237). O modelo ajustado é salvo como gpt2-medium355M-sft.pth (p. 238).

As três primeiras respostas do teste (p. 235-236): "The car is as fast as a bullet." para a referência "The car is as fast as lightning."; "The type of cloud associated with thunderstorms is a cumulus cloud.", quando o certo é cumulonimbus; e "The author of 'Pride and Prejudice' is Jane Austen." para a referência "Jane Austen.". Gerar as 110 leva cerca de 1 minuto numa A100 e 6 num MacBook Air M3 (p. 238).

---

## 13. Evaluating Instruction-Following Models (avaliação de modelos que seguem instruções)

Medir a qualidade de respostas em texto livre, quando não existe uma única resposta certa para comparar.

No capítulo 6 bastava contar acertos, porque a saída era uma classe. Aqui a referência é uma frase, e uma resposta pode estar certa sem bater palavra por palavra com ela, ou parecida e errada. O livro lista três formas usadas na prática (p. 236): benchmarks de resposta curta ou múltipla escolha, como o MMLU, que medem conhecimento geral; comparação por preferência humana contra outros LLMs, como a LMSYS Chatbot Arena; e benchmarks conversacionais automáticos, em que outro LLM, como o GPT-4, avalia as respostas, como o AlpacaEval. Como o objetivo é medir o desempenho conversacional, ou seja, responder de forma relevante, coerente e consistente, as duas últimas importam mais. A humana é cara: ler e dar nota a todas as 1 100 respostas exigiria muito esforço (p. 237). O livro fica com a automática (verbete 14), aplicada ao próprio conjunto de teste em vez de um benchmark público.

Das três primeiras respostas do teste (verbete 12), o livro considera a primeira e a última claramente certas, embora nenhuma das duas repita a referência, e a segunda próxima mas errada: nuvens cumulus podem virar cumulonimbus, que é a que produz tempestades (p. 236).

---

## 14. Scoring Responses with Another LLM (pontuação das respostas por outro LLM)

Pedir a um LLM maior, já ajustado para seguir instruções, que dê uma nota a cada resposta do modelo, usando a resposta de referência como gabarito.

É a versão do livro do AlpacaEval (p. 237): o avaliador é o Llama 3 de 8 bilhões de parâmetros, da Meta, rodando localmente pelo Ollama (verbete 15) (p. 238). O prompt traz a entrada formatada, a resposta correta e a resposta do modelo, e pede uma nota de 0 a 100 (p. 243-244). Na primeira versão, o avaliador devolve a nota com uma justificativa; para tirar uma média, o generate_model_scores acrescenta "Respond with the integer number only." ao prompt e descarta o que não vira inteiro (listing 7.11, p. 246). O método escala para muitas respostas e dá nota parcial a respostas meio certas, mas herda os limites do avaliador e não é totalmente determinístico: o livro sugere repetir a avaliação e tirar a média das notas (p. 247). Na literatura, essa abordagem costuma ser chamada de LLM-as-a-judge.

As três primeiras respostas recebem 85 (bullet no lugar de lightning), 40 (cumulus) e 95 (Jane Austen) (p. 244-245); na terceira, o avaliador escreve "I'd rate my own response", como se a resposta fosse dele. Sobre as 110 do teste, a média é 50.32 (p. 246). Como referência, o Llama 3 8B base, sem fine-tuning, faz 58.51 no mesmo teste, e o Llama 3 8B instruct, 82.6 (p. 247).

---

## 15. Ollama

Um aplicativo de código aberto para rodar LLMs localmente, usado no capítulo para servir o modelo avaliador.

É um invólucro em volta da biblioteca llama.cpp, que implementa LLMs em C/C++ puro para rodar com eficiência num notebook; só faz inferência, não treina nem ajusta modelos (p. 238). O servidor sobe com ollama serve (ou com o aplicativo, no macOS), e ollama run llama3 baixa o Llama 3 8B instruct, de 4.7 GB, que pede cerca de 16 GB de RAM (p. 240-241). Para quem tiver menos memória, o livro sugere o phi3, de 3.8 bilhões de parâmetros, que pede cerca de 8 GB; para quem tiver mais, o llama3:70b (p. 241). Do Python, o livro fala com o servidor pela API REST em http://localhost:11434/api/chat, e a função query_model fixa seed 123, temperatura 0 e contexto de 2 048 tokens (num_ctx) para deixar as respostas o mais repetíveis possível (listing 7.10, p. 242-243). Mesmo assim, o Ollama não dá os mesmos resultados em todos os sistemas operacionais (p. 247).

Perguntado "What do llamas eat?" pelo terminal, o Llama 3 responde que lhamas são ruminantes, com estômago de quatro compartimentos, e começa a lista pelas gramíneas; o livro avisa que a resposta pode variar de uma execução para outra (p. 241).

---

## 16. Preference Fine-Tuning (ajuste fino por preferências)

Um passo opcional depois do fine-tuning por instruções, que ajusta o modelo para responder do jeito que os usuários preferem.

O fine-tuning por instruções ensina o modelo a responder ao pedido; o ajuste por preferências trabalha sobre a forma das respostas, e serve para alinhar o modelo às preferências de usuários específicos (p. 247). O livro não o implementa e aponta a pasta 04_preference-tuning-with-dpo do repositório complementar, que usa o DPO (Direct Preference Optimization). Ele fecha o ciclo descrito no livro: arquitetura (capítulos 2 a 4), pré-treino (capítulo 5) e fine-tuning (capítulos 6 e 7).

Na figura 7.21 (p. 248), o mesmo modelo de base (foundation model) se divide em dois: o classificador do capítulo 6, treinado com um dataset de classes, e o assistente pessoal deste capítulo, treinado com um dataset de instruções. O ajuste por preferências entraria depois do assistente.
