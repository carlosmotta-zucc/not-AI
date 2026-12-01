# Entregável 4 — Avaliação do modelo de classificação

**95,67% de acurácia no teste é o começo da avaliação, não o fim.** O livro mede a acurácia nos três conjuntos e encerra (p. 200). Este documento mede o classificador do capítulo 6 em tudo o que não participou do seu treino — validação, teste, as 4 078 mensagens que o balanceamento descartou e mensagens escritas para o teste — e pergunta o que o número esconde: que tipo de erro o modelo comete, se ele sabe quando está em dúvida, o que acontece na proporção real de spam, se ele lê o conteúdo ou o tamanho da mensagem, e quanto do teste ele já tinha visto. As métricas estão em [`src/classification/metrics.py`](../../src/classification/metrics.py); os números vêm de [`avaliacao.md`](../../experimentos/sprint06/resultados/avaliacao.md) (A1 a A8).

---

## 1. Protocolo

**O que é avaliado.** O classificador do livro (`BOOK_CLASSIFICATION_CONFIG`: GPT-2 small, cabeça de 2 classes, último bloco e norma final treináveis, 5 épocas), gravado por `livro_exemplos.py` e lido de `checkpoints/sprint06-classificador-spam.pth`. "Antes" é o mesmo modelo no estado da seção 6.5: corpo pré-treinado, cabeça sorteada com seed 123, nenhum passo de treino.

**Com que dados.** Nada que o treino tenha usado:

| Conjunto | Mensagens | Spam | Papel |
| -------- | --------- | ---- | ----- |
| validação | 149 | 79 | acompanhou o treino; nenhuma decisão do livro foi tomada olhando para ela, mas os experimentos F1–F3 a usam |
| teste | 300 | 151 | só olhado aqui |
| ham fora do balanceamento | 4 078 | 0 | texto real, na proporção real; nenhuma etapa o viu |
| mensagens novas | 13 | 7 | escritas para o teste, fora do conjunto de dados |

**Que métricas.** Spam é a classe positiva. Da matriz de confusão (`confusion_matrix`) saem:

- **acurácia**: a fração de mensagens certas;
- **precisão**: das mensagens marcadas como spam, quantas eram spam — o que importa a quem não quer perder uma mensagem legítima;
- **revocação**: dos spams que existiam, quantos foram pegos — o que importa a quem não quer spam na caixa;
- **F1**: a média harmônica das duas, que só é alta se as duas forem;
- **especificidade**: das mensagens legítimas, quantas passaram (1 − taxa de falso positivo).

Com 300 mensagens, cada uma vale 0,33 ponto percentual, e o intervalo de 95% (Wilson) em torno de 95,67% vai de 92,7% a 97,5%. Diferenças menores que isso entre duas variantes são ruído, e os relatórios mostram o intervalo ao lado da acurácia.

---

## 2. Antes × depois do fine-tuning (A1)

| | Acurácia | Precisão | Revocação | F1 | Especificidade | Perda |
| - | -------- | -------- | --------- | -- | -------------- | ----- |
| antes: teste | 50,33% | 50,33% | 100,00% | 0,670 | 0,00% | 2,549 |
| depois: treino | 97,21% | 98,02% | 96,30% | 0,971 | 98,10% | 0,096 |
| depois: validação | 97,32% | 97,47% | 97,47% | 0,975 | 97,14% | 0,089 |
| depois: teste | **95,67%** | 97,92% | 93,38% | **0,956** | 97,99% | 0,118 |
| regra do comprimento (> 31 tokens): teste | 83,00% | 82,47% | 84,11% | 0,833 | 81,88% | — |

```
                     antes                              depois
               previsto: não spam  spam          previsto: não spam  spam
de fato não spam          0         149                    146          3
de fato spam              0         151                     10        141
```

**Antes**, o modelo chama as 300 mensagens de spam, todas com probabilidade acima de 0,8 (A2). A cabeça sorteada não tem como saber o que é spam; o que ela produz é um viés constante, que por acaso cai do lado "spam" para qualquer mensagem. A acurácia de 50,33% é exatamente a fração de spam do teste (151/300): o modelo não discrimina nada. (O livro mede 46,25 a 48,75% sobre 10 lotes de cada conjunto; o projeto reproduz esses números no L6, e aqui os conjuntos são inteiros.)

**Depois**, a perda do teste cai 22 vezes (2,549 → 0,118) e a acurácia vai a 95,67%. Três leituras:

- **Não há sobreajuste que importe.** Treino (97,21%) e validação (97,32%) são iguais; o teste fica 1,6 ponto abaixo, dentro do intervalo de confiança. Com 5,7% dos pesos livres e lr 5·10⁻⁵, cinco épocas não bastam para decorar mil mensagens.
- **Os erros são assimétricos: 10 spams passaram, 3 mensagens legítimas foram barradas.** Precisão alta (97,92%) e revocação menor (93,38%). Para um filtro de spam é o lado bom do erro — perder uma mensagem legítima costuma custar mais do que receber um spam —, mas a seção 5 mostra que a precisão no balanceado é otimista.
- **A régua certa não é 50%.** A última linha é uma regra sem modelo nenhum: "spam se a mensagem tiver mais de 31 tokens", o limiar que mais acerta no treino. Ela acerta 83% do teste, porque no treino as spam têm em média o dobro de tokens das ham (41,7 contra 19,3). O fine-tuning ganha 12,7 pontos sobre ela — é esse o tamanho do que o modelo aprendeu além do comprimento. A seção 7 investiga onde.

O quanto o resultado depende do pré-treino está no [Entregável 3](02-fine-tuning-classificacao.md) (F3): os mesmos dados e o mesmo treino, partindo de pesos aleatórios.

---

## 3. Confiança e calibração (A2)

![Probabilidade de spam no teste, antes e depois](../../experimentos/sprint06/resultados/figuras/avaliacao-confianca.png)

| Modelo | p(spam) < 0,2 | 0,2 a 0,4 | 0,4 a 0,6 | 0,6 a 0,8 | ≥ 0,8 |
| ------ | ------------- | --------- | --------- | --------- | ----- |
| antes | 0 | 0 | 0 | 0 | 300 |
| depois | 147 | 7 | 5 | 6 | 135 |

Antes, o modelo é **confiante e errado** metade das vezes: confiança não é conhecimento, e um softmax sobre logits sem treino dá números perto de 1 tanto quanto qualquer outra coisa. Depois, a distribuição fica bimodal: 282 das 300 mensagens têm p(spam) abaixo de 0,2 ou acima de 0,8, e só 18 ficam no meio.

| Confiança na classe escolhida | Mensagens | Acerto |
| ----------------------------- | --------- | ------ |
| 0,50 a 0,80 | 18 | 50% |
| 0,80 a 0,90 | 14 | 100% |
| 0,90 a 0,99 | 74 | 95,95% |
| 0,99 a 1,00 | 194 | 99,48% |

A confiança **acompanha** o acerto: nas 194 mensagens com mais de 99% de confiança, o modelo erra uma; nas 18 abaixo de 80%, erra metade — 9 dos 13 erros do teste estão nessa faixa. Os números por faixa são pequenos demais para medir calibração fina (a faixa 0,6–0,7 tem 5 mensagens), mas o uso prático é claro: uma confiança abaixo de 0,8 marca as mensagens que merecem um segundo olhar, e as de 0,99 para cima quase nunca estão erradas.

---

## 4. Os erros (A3)

Os 13 erros do teste, lidos um a um, se agrupam em quatro tipos:

- **Spam sem cara de spam**, com o modelo muito seguro do contrário: "Filthy stories and GIRLS waiting for your" (p(spam) = 0,002), "Hello. We need some posh birds and chaps to user trial prods for champneys..." (0,012). Nenhuma palavra de prêmio, ganho ou resposta paga.
- **Rótulo discutível**: "Do you realize that in about 40 years, we'll have thousands of old ladies running around with tattoos?" está rotulada como spam no conjunto. É uma piada encaminhada; o modelo diz não spam (0,028), e é difícil dizer que ele erra. Conjuntos rotulados à mão têm ruído, e parte do erro medido é dele.
- **Spam curta com vocabulário de spam, perto da fronteira**: "For your chance to WIN a FREE Bluetooth Headset then simply reply back with "ADP"" (0,36), "Ringtone Club: Gr8 new polys direct to your mobile every week !" (0,38), "Money i have won wining number 946 wot do i do next" (0,44). O conteúdo puxa para spam, o tamanho puxa para o outro lado, e o tamanho ganha por pouco (seção 7).
- **Legítima com cara de outra coisa** (os 3 falsos positivos): uma notificação bancária de transferência ("NEFT Transaction with reference number ... has been credited", 0,75), uma corrente com a ortografia embaralhada de propósito (0,68) e um recado com e-mail de contato (0,52). Vocabulário financeiro, texto de corrente, endereço para contato — traços que, no conjunto, aparecem mais em spam.

---

## 5. Na proporção real de spam (A4)

O teste tem 50% de spam porque o livro balanceou o conjunto. O SMS Spam Collection original tem 13,4%, e as 4 078 mensagens `ham` que o balanceamento descartou permitem medir o classificador nesse mundo.

| Grandeza | Valor |
| -------- | ----- |
| ham descartadas marcadas como spam | 114 de 4 078 (2,80%) |
| especificidade: ham descartadas / teste balanceado | 97,20% / 97,99% |
| precisão no teste balanceado (50% spam) | 97,92% |
| precisão esperada com 13,4% de spam | **83,80%** |
| precisão simulada: 151 spam do teste + 975 ham descartadas | 84,94% (25 falsos positivos) |

A taxa de falso positivo nas ham descartadas (2,80%) confirma a do teste (2,01%): o classificador trata mensagens legítimas novas como tratou as do teste. O que muda é a **precisão**, e só por aritmética: com 13,4% de spam, cada spam pego vem acompanhado de mais mensagens legítimas candidatas a falso positivo. Pela regra de Bayes, P(spam | marcado) = R·π / (R·π + FPR·(1 − π)), com R = 93,38%, FPR = 2,80% e π = 13,4%: **83,80%**. Montar o conjunto na proporção real e contar dá o mesmo (84,94%). O mesmo classificador, com a mesma especificidade, passa de 97,9% para ~84% de precisão — **uma em cada seis mensagens marcadas como spam seria legítima**.

É a principal ressalva ao número do livro: a acurácia e a precisão num conjunto balanceado não dizem como o filtro se comporta na caixa de entrada real. Um uso real pediria subir o limiar de decisão (exigir p(spam) acima de 0,9, por exemplo, o que a seção 3 indica ser seguro) ou treinar na proporção real.

Os falsos positivos mais confiantes (p(spam) ≥ 0,999) são todos do mesmo tipo: textos longos de corrente — "A Boy loved a gal...", "Sad story of a Man...", mensagens de felicitações em série —, vários deles **duplicados** no conjunto (a mesma corrente encaminhada mais de uma vez). Entre eles está a mensagem "Keep ur problems in ur heart..." que o leitor de CSV juntou com duas outras ([Entregável 3](02-fine-tuning-classificacao.md), seção 2): três mensagens coladas, longas o bastante para parecer spam. Comprimento e estilo de corrente são pistas fortes, e aqui enganam.

---

## 6. O padding na hora de classificar (A5)

O classificador foi treinado com toda mensagem completada até 120 tokens e lido na posição 119. A A5 classifica as mesmas 300 mensagens de teste com outros comprimentos de padding:

| Entrada | Acurácia de teste |
| ------- | ----------------- |
| sem padding (lida no último token da própria mensagem) | **50,33%** |
| padding até 120 (o do treino) | 95,67% |
| padding até 160 | 95,00% |
| padding até 256 | 94,00% |
| padding até 512 | 94,33% |
| padding até 1 024 | **50,33%** |

**Sem padding, o classificador não funciona**: 50,33% é chamar tudo de spam. Na seção 3 do [Entregável 3](02-fine-tuning-classificacao.md) aparece o motivo: em 1 044 das 1 045 mensagens de treino, a última posição é um `<|endoftext|>`. A cabeça aprendeu a ler o vetor de um token de padding que atendeu à mensagem inteira — um token que funciona como resumo da mensagem. Lida no último token da própria mensagem, ela recebe um vetor de outro tipo, que nunca viu.

Até 512 tokens de padding, a decisão quase não muda (no máximo −1,7 ponto, dentro do intervalo de confiança); com 1 024, desaba. O relatório não isola a causa; a hipótese mais simples é que, com mais de 900 tokens de padding iguais, a atenção da última posição se divide entre eles e o sinal das ≤ 92 posições da mensagem fica diluído além do que o modelo encontrou no treino. (O exercício 6.1 do livro, que **treina** com padding até 1 024, chega a 78,33%: o problema não é o comprimento em si, mas a diferença entre treino e uso.)

Duas consequências práticas, ambas já no código: `classify_text` aplica o **mesmo** padding do treino, e `save_classifier` grava o `max_length` junto com os pesos. O padding também custa tempo: classificar o teste leva 8 s sem padding, 19 s com 120 tokens e ~4,5 min com 1 024.

---

## 7. Conteúdo ou comprimento? (A7)

A seção 2 mostrou que o comprimento sozinho acerta 83%. A A7 divide o teste pelos dois critérios. Nos grupos "ham longa" e "spam curta", o comprimento aponta a classe errada — a regra erra 100% deles:

| Grupo do teste | Mensagens | Regra do comprimento | Classificador | p(spam) média |
| -------------- | --------- | -------------------- | ------------- | ------------- |
| ham curta | 122 | acerta | 100,00% | 0,017 |
| spam longa | 127 | acerta | 97,64% | 0,957 |
| ham longa | 27 | erra | 88,89% | 0,156 |
| spam curta | 24 | erra | **70,83%** | 0,752 |

O classificador **lê o conteúdo**: onde o comprimento engana, ele ainda acerta 89% das ham longas e 71% das spam curtas. Mas é justamente aí que ele cai: 98,8% de acerto onde comprimento e conteúdo concordam, 80% onde discordam. Por tamanho, a faixa mais difícil é a da fronteira, 21 a 31 tokens (91,43%), onde as duas classes se misturam (16 spam em 35 mensagens).

As mensagens novas (A6) mostram o mesmo efeito em forma de par: "Congratulations! Your number was selected for a FREE cruise. Reply YES to claim now." sai spam (75,7%), e a versão curta, "You won a free cruise! Reply YES", sai **não spam com 96,5%** — o único erro das 13. O modelo aprendeu o que distingue spam de não spam **neste conjunto**, e nele o comprimento é uma das pistas mais fortes.

---

## 8. Mensagens novas (A6)

| Tipo | Resultado depois do fine-tuning |
| ---- | ------------------------------- |
| as duas mensagens do livro | certas (spam 62,2%, não spam 98,0%) |
| golpes atuais: entrega com taxa, banco suspenso, cruzeiro grátis | certos, com confiança moderada (72 a 78%) |
| legítimas com palavras de spam ("free", "urgent", "call") | certas, todas com mais de 99% |
| português: prêmio de R$ 1 000 / convite para jantar | certas (94,2% e 94,6%) |
| spam curta ("You won a free cruise! Reply YES") | **errada** (não spam, 96,5%) |

Antes do ajuste, as 13 saem spam com ~99%. Depois, 12 de 13 estão certas. Dois pontos chamam atenção. Os golpes de hoje (taxa de entrega, conta bancária), que não existiam no formato atual quando o conjunto foi montado (2012), são pegos, mas com confiança bem menor que o spam clássico do conjunto ("WIN a brand new iPhone! Text WIN to 80085", 99,1%). E as duas mensagens em português, língua que o GPT-2 quase não viu no pré-treino e que não aparece no fine-tuning, saem certas: o que se transfere ali é provavelmente estrutura (pontuação, "R$ 1.000", "Responda SIM", comprimento), e não o significado das palavras. Com duas mensagens, isso é uma observação, não uma medida.

---

## 9. Mensagens repetidas: o que o teste realmente mede (A8)

O arquivo tem 5 572 mensagens, mas só 5 169 distintas: spam em massa chega muitas vezes com o mesmo texto. O livro divide o conjunto sem remover repetições, e **37 das 300 mensagens de teste (33 spam) são cópias exatas de mensagens do treino** — na validação, 13 de 149. Elas não são dados que o treino não viu.

| Conjunto | Mensagens | Spam | Acurácia | IC 95% | F1 | Regra do comprimento |
| -------- | --------- | ---- | -------- | ------ | -- | -------------------- |
| teste: todas | 300 | 151 | 95,67% | 92,7% a 97,5% | 0,956 | 83,00% |
| teste: repetidas do treino | 37 | 33 | 100,00% | 90,6% a 100,0% | 1,000 | 94,59% |
| teste: **inéditas** | **263** | 118 | **95,06%** | 91,7% a 97,1% | **0,943** | 81,37% |
| validação: inéditas | 136 | 69 | 97,06% | 92,7% a 98,9% | 0,971 | 82,35% |

As 37 repetidas saem todas certas, e tirá-las baixa a acurácia de teste de 95,67% para **95,06%** e o F1 de 0,956 para 0,943. A inflação é pequena (0,6 ponto, dentro do intervalo de confiança) porque o modelo também acerta quase tudo o que é inédito, mas é sistemática: as repetidas são quase todas spam, a classe em que o modelo mais erra. A medida honesta do que o classificador faz com mensagens novas é a das inéditas.

---

## 10. Resumo

| Pergunta | Resposta |
| -------- | -------- |
| O fine-tuning funcionou? | Sim: de 50% (chuta "spam" para tudo) a 95,67% no teste, F1 0,956; 95,06% nas mensagens realmente inéditas |
| Sobreajustou? | Não: treino 97,21%, validação 97,32%, teste dentro do intervalo |
| Que erro ele comete? | Mais spam que passa (10) que legítima barrada (3); spam curta e sem vocabulário típico |
| Sabe quando está em dúvida? | Sim, grosso modo: abaixo de 0,8 de confiança acerta metade; acima de 0,99, quase tudo |
| E na proporção real? | Especificidade igual (97,2%), mas precisão cai para ~84%: 1 em 6 marcadas seria legítima |
| Lê o conteúdo? | Sim, mas usa muito o comprimento: 71% nas spam curtas contra 98% nas longas |
| É robusto ao formato da entrada? | Não: sem o padding do treino, cai para 50% |

Os limites da avaliação são os do conjunto: 300 mensagens de teste (±2,5 pontos), SMS em inglês britânico de 2012, rótulos com algum ruído e mensagens repetidas. As conclusões sobre o comportamento do modelo (comprimento, padding, proporção real) são mais firmes que a terceira casa da acurácia.
