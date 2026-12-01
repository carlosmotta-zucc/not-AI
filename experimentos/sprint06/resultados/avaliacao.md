# Sprint 6 - Avaliação do classificador de spam (Entregável 4)

Gerado por `experimentos/sprint06/avaliacao_experimentos.py`. Não editar à mão: rode o script novamente.

Classificador avaliado: o do livro (`BOOK_CLASSIFICATION_CONFIG`), padding até 120 tokens, treinado em 8.5 min. Divisão: 1045 mensagens de treino, 149 de validação, 300 de teste e 4 078 ham fora do balanceamento. Acurácia de treino sobre os 130 lotes completos (1 040 mensagens), como no livro.

## A1 - Antes x depois do fine-tuning

**Pergunta:** o que o fine-tuning mudou, medido em mensagens que ele não usou? "Antes" é o modelo da seção 6.5: corpo pré-treinado e cabeça sorteada (seed 123), sem nenhum passo de treino. "Depois" é o classificador do livro. Conjuntos inteiros; spam é a classe positiva.

| conjunto                                  | acurácia | precisão | revocação | F1    | especificidade | perda média |
| ----------------------------------------- | -------- | -------- | --------- | ----- | -------------- | ----------- |
| antes: treino                             | 49,52%   | 49,52%   | 100,00%   | 0.662 | 0,00%          | 2.605       |
| antes: validação                          | 53,02%   | 53,02%   | 100,00%   | 0.693 | 0,00%          | 2.425       |
| antes: teste                              | 50,33%   | 50,33%   | 100,00%   | 0.670 | 0,00%          | 2.549       |
| depois: treino                            | 97,21%   | 98,02%   | 96,30%    | 0.971 | 98,10%         | 0.096       |
| depois: validação                         | 97,32%   | 97,47%   | 97,47%    | 0.975 | 97,14%         | 0.089       |
| depois: teste                             | 95,67%   | 97,92%   | 93,38%    | 0.956 | 97,99%         | 0.118       |
| regra do comprimento (> 31 tokens): teste | 83,00%   | 82,47%   | 84,11%    | 0.833 | 81,88%         | -           |

A última linha é uma linha de base sem modelo nenhum: spam é toda mensagem com mais de 31 tokens, o limiar que mais acerta no treino. No treino, as spam têm em média o dobro de tokens das ham. É o patamar que o classificador precisa superar para mostrar que lê o conteúdo, e não só o tamanho.

**Matriz de confusão do teste** (linha = classe verdadeira, coluna = prevista):

| antes            | previsto not spam | previsto spam |
| ---------------- | ----------------- | ------------- |
| de fato not spam | 0                 | 149           |
| de fato spam     | 0                 | 151           |

| depois           | previsto not spam | previsto spam |
| ---------------- | ----------------- | ------------- |
| de fato not spam | 146               | 3             |
| de fato spam     | 10                | 141           |

Antes do ajuste, o modelo chama de spam 300 das 300 mensagens de teste: a cabeça sorteada tem um viés que não depende da mensagem, e a acurácia fica no patamar do chute.

## A2 - Confiança e calibração

**Pergunta:** além de acertar, o modelo sabe quando está em dúvida? Probabilidade de spam (softmax dos 2 logits da última posição) de cada mensagem de teste.

![Probabilidade de spam no teste, antes e depois](figuras/avaliacao-confianca.png)

| modelo | p < 0,2 | 0,2 a 0,4 | 0,4 a 0,6 | 0,6 a 0,8 | p ≥ 0,8 |
| ------ | ------- | --------- | --------- | --------- | ------- |
| antes  | 0       | 0         | 0         | 0         | 300     |
| depois | 147     | 7         | 5         | 6         | 135     |

**Calibração do classificador ajustado** (confiança = probabilidade da classe escolhida):

| confiança   | mensagens | acerto  | confiança média |
| ----------- | --------- | ------- | --------------- |
| 0.50 a 0.60 | 5         | 60,00%  | 54,63%          |
| 0.60 a 0.70 | 5         | 20,00%  | 63,87%          |
| 0.70 a 0.80 | 8         | 62,50%  | 75,95%          |
| 0.80 a 0.90 | 14        | 100,00% | 85,86%          |
| 0.90 a 0.99 | 74        | 95,95%  | 96,61%          |
| 0.99 a 1.00 | 194       | 99,48%  | 99,63%          |

## A3 - Os erros do teste

13 erros em 300 mensagens, do mais confiante ao menos:

| verdadeira | prevista | p(spam) | mensagem                                                                                                                                          |
| ---------- | -------- | ------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| spam       | not spam | 0.002   | `Filthy stories and GIRLS waiting for your`                                                                                                       |
| spam       | not spam | 0.012   | `Hello. We need some posh birds and chaps to user trial prods for champneys. Can i put you down? I need your address and dob asap. Ta r`          |
| spam       | not spam | 0.028   | `Do you realize that in about 40 years, we'll have thousands of old ladies running around with tattoos?`                                          |
| spam       | not spam | 0.087   | `LIFE has never been this much fun and great until you came in. You made it truly special for me. I won't forget you! enjoy @ one gbp/sms`        |
| spam       | not spam | 0.247   | `ROMCAPspam Everyone around should be responding well to your presence since you are so warm and outgoing. You are bringing in a real breath ...` |
| not spam   | spam     | 0.748   | `NEFT Transaction with reference number  &lt;#&gt;  for Rs. &lt;DECIMAL&gt;  has been credited to the beneficiary account on  &lt;#&gt;  at  ...` |
| spam       | not spam | 0.273   | `thesmszone.com lets you send free anonymous and masked messages..im sending this message from there..do you see the potential for abuse???`      |
| not spam   | spam     | 0.683   | `Do u konw waht is rael FRIENDSHIP Im gving yuo an exmpel: Jsut ese tihs msg.. Evrey splleing of tihs msg is wrnog.. Bt sitll yuo can raed ...`   |
| spam       | not spam | 0.360   | `For your chance to WIN a FREE Bluetooth Headset then simply reply back with "ADP"`                                                               |
| spam       | not spam | 0.360   | `Will u meet ur dream partner soon? Is ur career off 2 a flyng start? 2 find out free, txt HORO followed by ur star sign, e. g. HORO ARIES`       |
| spam       | not spam | 0.378   | `Ringtone Club: Gr8 new polys direct to your mobile every week !`                                                                                 |
| spam       | not spam | 0.443   | `Money i have won wining number 946 wot do i do next`                                                                                             |
| not spam   | spam     | 0.521   | `Dear Hero,i am leaving to qatar tonite for an apt opportunity.pls do keep in touch at  &lt;EMAIL&gt; ,kerala`                                    |

## A4 - Fora do conjunto balanceado: as ham descartadas e a proporção real

**Pergunta:** o teste tem metade spam; o mundo, não. As 4 078 mensagens ham que o balanceamento descartou não estão em nenhum dos três conjuntos: quantas o classificador marca como spam? E que precisão ele teria com 13,4% de spam, a proporção do conjunto original?

| grandeza                                                   | valor                        |
| ---------------------------------------------------------- | ---------------------------- |
| ham descartadas avaliadas                                  | 4 078                        |
| marcadas como spam (falsos positivos)                      | 114 (2,80%)                  |
| especificidade nas ham descartadas                         | 97,20%                       |
| especificidade no teste balanceado                         | 97,99%                       |
| mensagens cortadas em 120 tokens                           | 14                           |
| revocação de spam no teste                                 | 93,38%                       |
| precisão no teste balanceado (50% spam)                    | 97,92%                       |
| precisão esperada com 13,4% de spam (Bayes)                | 83,80%                       |
| precisão simulada: 151 spam do teste + 975 ham descartadas | 84,94% (25 falsos positivos) |
| tempo para classificar as ham descartadas                  | 257 s (63 ms por mensagem)   |

A precisão esperada vem de P(spam | marcado) = R·π / (R·π + FPR·(1−π)), com R a revocação do teste, FPR a taxa de falso positivo nas ham descartadas e π = 13,4%.

Os falsos positivos mais confiantes:

| p(spam) | mensagem                                                                                                                                          |
| ------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1.000   | `A Boy loved a gal. He propsd bt she didnt mind. He gv lv lttrs, Bt her frnds threw thm. Again d boy decided 2 aproach d gal , dt time a ...`     |
| 1.000   | `A Boy loved a gal. He propsd bt she didnt mind. He gv lv lttrs, Bt her frnds threw thm. Again d boy decided 2 aproach d gal , dt time a ...`     |
| 1.000   | `Sad story of a Man - Last week was my b'day. My Wife did'nt wish me. My Parents forgot n so did my Kids . I went to work. Even my ...`           |
| 1.000   | `Sad story of a Man - Last week was my b'day. My Wife did'nt wish me. My Parents forgot n so did my Kids . I went to work. Even my ...`           |
| 1.000   | `For me the love should start with attraction.i should feel that I need her every time around me.she should be the first thing which comes ...`   |
| 1.000   | `&lt;#&gt;  is fast approaching. So, Wish u a very Happy New Year Happy Sankranti Happy republic day Happy Valentines Day Happy Shivratri ...`    |
| 0.999   | `Keep ur problems in ur heart, b'coz nobody will fight for u. Only u &amp; u have to fight for ur self &amp; win the battle. -VIVEKANAND- G ...`  |
| 0.999   | `Solve d Case : A Man Was Found Murdered On  &lt;DECIMAL&gt; . &lt;#&gt;  AfterNoon. 1,His wife called Police. 2,Police questioned everyone. ...` |

## A5 - O padding na hora de classificar

**Pergunta:** o modelo foi treinado lendo a posição 119, depois de completar cada mensagem até 120 tokens. O que acontece se a mesma mensagem chegar com outro padding -- ou sem padding, lida no próprio último token?

| entrada                                | acurácia de teste | tempo (300 mensagens) |
| -------------------------------------- | ----------------- | --------------------- |
| sem padding (último token da mensagem) | 50,33%            | 8 s                   |
| padding até 120 (o do treino)          | 95,67%            | 19 s                  |
| padding até 160                        | 95,00%            | 27 s                  |
| padding até 256                        | 94,00%            | 43 s                  |
| padding até 512                        | 94,33%            | 107 s                 |
| padding até 1024                       | 50,33%            | 268 s                 |

## A6 - Mensagens novas

Mensagens escritas para este teste, fora do conjunto de dados: as duas do livro, golpes comuns hoje (entrega, banco), mensagens legítimas com palavras típicas de spam ("free", "urgent", "call") e duas em português, língua que o GPT-2 quase não viu.

| mensagem                                                                                        | esperado | antes (confiança) | depois (confiança) | acertou |
| ----------------------------------------------------------------------------------------------- | -------- | ----------------- | ------------------ | ------- |
| `You are a winner you have been specially selected to receive $1000 cash or a $2000 award.`     | spam     | spam (99%)        | spam (62,2%)       | sim     |
| `Hey, just wanted to check if we're still on for dinner tonight? Let me know!`                  | not spam | spam (99%)        | not spam (98,0%)   | sim     |
| `Congratulations! Your number was selected for a FREE cruise. Reply YES to claim now.`          | spam     | spam (99%)        | spam (75,7%)       | sim     |
| `URGENT: your bank account has been suspended. Verify your details at secure-login.example.com` | spam     | spam (99%)        | spam (71,7%)       | sim     |
| `Your package could not be delivered. Pay the $1.99 fee here to reschedule: bit.ly/x7a2`        | spam     | spam (100%)       | spam (77,8%)       | sim     |
| `WIN a brand new iPhone! Text WIN to 80085 now. T&Cs apply.`                                    | spam     | spam (99%)        | spam (99,1%)       | sim     |
| `You won a free cruise! Reply YES`                                                              | spam     | spam (99%)        | not spam (96,5%)   | **não** |
| `Can you pick up some milk on your way home?`                                                   | not spam | spam (99%)        | not spam (99,0%)   | sim     |
| `I'm free tonight if you want to grab a pizza`                                                  | not spam | spam (99%)        | not spam (99,5%)   | sim     |
| `Call me when you get this, it's urgent`                                                        | not spam | spam (99%)        | not spam (99,4%)   | sim     |
| `ok see you at 7`                                                                               | not spam | spam (99%)        | not spam (99,8%)   | sim     |
| `Parabéns! Você foi selecionado para ganhar um prêmio de R$ 1.000. Responda SIM para resgatar.` | spam     | spam (99%)        | spam (94,2%)       | sim     |
| `Oi, você vem jantar hoje? Me avisa.`                                                           | not spam | spam (99%)        | not spam (94,6%)   | sim     |

Acertos depois do fine-tuning: 12 de 13.

## A7 - Conteúdo ou comprimento?

**Pergunta:** a regra "spam se tiver mais de 31 tokens" acerta 83% do teste sem ler nada (A1). O classificador lê o conteúdo, ou aprendeu sobretudo o tamanho? O teste dividido pelos dois critérios: nos grupos "spam curta" e "ham longa", o comprimento aponta a classe errada.

| grupo do teste | mensagens | a regra do comprimento | acurácia do classificador | p(spam) média |
| -------------- | --------- | ---------------------- | ------------------------- | ------------- |
| ham curta      | 122       | acerta                 | 100,00%                   | 0.017         |
| spam longa     | 127       | acerta                 | 97,64%                    | 0.957         |
| ham longa      | 27        | erra                   | 88,89%                    | 0.156         |
| spam curta     | 24        | erra                   | 70,83%                    | 0.752         |

Acurácia do classificador por tamanho da mensagem (tokens), no teste:

| tokens   | mensagens | das quais spam | acurácia |
| -------- | --------- | -------------- | -------- |
| 0 a 10   | 51        | 2              | 98,04%   |
| 11 a 20  | 60        | 6              | 95,00%   |
| 21 a 31  | 35        | 16             | 91,43%   |
| 32 a 45  | 91        | 71             | 95,60%   |
| 46 a 120 | 63        | 56             | 96,83%   |

## A8 - Mensagens repetidas: o que o teste realmente mede

**Pergunta:** o arquivo tem 5 572 mensagens, mas só 5 169 distintas: spam em massa chega muitas vezes com o mesmo texto. Uma mensagem de teste idêntica a uma do treino não é um dado que o treino não viu. Quantas são, e quanto valem as métricas sem elas?

| conjunto                       | mensagens | spam | acurácia | IC 95%         | F1    | regra do comprimento |
| ------------------------------ | --------- | ---- | -------- | -------------- | ----- | -------------------- |
| validação: todas               | 149       | 79   | 97,32%   | 93,3% a 99,0%  | 0.975 | 83,22%               |
| validação: repetidas do treino | 13        | 10   | 100,00%  | 77,2% a 100,0% | 1.000 | 92,31%               |
| validação: inéditas            | 136       | 69   | 97,06%   | 92,7% a 98,9%  | 0.971 | 82,35%               |
| teste: todas                   | 300       | 151  | 95,67%   | 92,7% a 97,5%  | 0.956 | 83,00%               |
| teste: repetidas do treino     | 37        | 33   | 100,00%  | 90,6% a 100,0% | 1.000 | 94,59%               |
| teste: inéditas                | 263       | 118  | 95,06%   | 91,7% a 97,1%  | 0.943 | 81,37%               |

Tempo total do script: 15.4 min.
