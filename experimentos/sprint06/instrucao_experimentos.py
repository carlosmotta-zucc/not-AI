"""Experimentos do fine-tuning por instruções (Entregável 5, capítulo 7).

I1  Antes x depois: o GPT-2 medium sem ajuste e o ajustado do livro, medidos no
    teste com duas réguas -- a perda do livro (todos os alvos válidos) e a
    perda só nos tokens da resposta -- e cinco respostas lado a lado.
I2  Máscara da instrução (exercício 7.2): o mesmo fine-tuning, com a perda
    calculada só sobre a resposta. Quanto do alvo deixa de contar, as curvas,
    as perdas no teste nas mesmas duas réguas e as 110 respostas do teste,
    gravadas em resultados/respostas-mascara.json para a avaliação.

Por que duas réguas. A perda que o treino de cada modelo minimiza não é a
mesma: sem a máscara, ela cobre o prompt e a resposta; com a máscara, só a
resposta. Comparar as curvas de treino dos dois seria comparar números de
contas diferentes -- o modelo mascarado teria perda maior sem ser pior,
porque a resposta é a parte difícil de prever (o preâmbulo se repete igual
em todas as entradas). A régua comum é a perda só nos tokens da resposta,
medida nos mesmos lotes de teste para todos os modelos; a avaliação das
respostas geradas (avaliacao_instrucoes.py) é a outra.

Depende do modelo do livro gravado por livro_instrucoes.py (L13) e das
respostas dele (L14). Custo: o fine-tuning da I2 leva cerca de uma hora em CPU
e ~9 GB de RAM; as 110 respostas, uns 25 minutos.

Uso:
    python experimentos/sprint06/instrucao_experimentos.py
    python experimentos/sprint06/instrucao_experimentos.py --rapido   # GPT-2 small, poucos lotes: só confere que roda
"""

import argparse
import math
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import comum  # noqa: E402
from comum import (  # noqa: E402
    BOOK_RESPONSES_NAME,
    DEVICE,
    INK_SECONDARY,
    MASKED_RESPONSES_NAME,
    SERIES_COLORS,
    Report,
    compact,
    curves,
    free_memory,
    legend,
    new_axes,
    pct,
    save_figure,
    thousands,
    utf8_console,
)
from src.instruction import (  # noqa: E402
    BOOK_INSTRUCTION_CONFIG,
    IGNORE_INDEX,
    InstructionSplits,
    create_instruction_loaders,
    finetune_instruction,
    format_input,
    generate_response,
    generate_test_responses,
    instruction_loader_loss,
    load_responses,
    prepare_instruction_splits,
    save_responses,
    score_response,
)
from src.pretrained import load_pretrained_gpt2  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402

BEFORE_RESPONSES = 5
# O modelo sem ajuste quase nunca gera o <|endoftext|>: com o limite de 256
# tokens do livro, cada resposta levaria ~2 min em CPU. 64 tokens bastam para
# ver o comportamento.
BEFORE_RESPONSE_TOKENS = 64


def test_losses(modelo, regua_livro, regua_resposta) -> dict[str, float]:
    """Perda no teste inteiro com as duas réguas (média simples dos lotes, como o livro)."""
    return {
        "livro": instruction_loader_loss(modelo, regua_livro),
        "resposta": instruction_loader_loss(modelo, regua_resposta),
    }


def counted_targets(loader) -> tuple[int, int]:
    """(alvos que contam, posições) numa passada pelo loader."""
    validos = posicoes = 0
    for _, alvos in loader:
        validos += int((alvos != IGNORE_INDEX).sum())
        posicoes += alvos.numel()
    return validos, posicoes


def experiment_i1(report: Report, splits: InstructionSplits, bpe: BPETokenizer, cfg, rapido: bool):
    """I1: antes x depois."""
    report.write("## I1 - Antes x depois do fine-tuning")
    report.write()
    report.write(
        f"**Pergunta:** quanto o fine-tuning muda o modelo, medido no teste ({len(splits.test)} "
        "entradas que o treino não viu)? Hipótese: o prompt é inglês comum, que o modelo "
        "pré-treinado já prevê razoavelmente; a mudança deve aparecer sobretudo na resposta."
    )
    report.write()
    report.write(
        f"**Configuração:** `{cfg.model_name}` com os pesos da OpenAI, sem ajuste, e o modelo "
        "ajustado do livro (`checkpoints/sprint06-instrucoes-gpt2-medium.pth`, gravado por "
        "`livro_instrucoes.py`). Lotes de teste em ordem fixa, os mesmos para os dois. Régua do "
        "livro: a média simples das perdas dos lotes, com todos os alvos que não são -100 "
        "(prompt, resposta e o `<|endoftext|>` final). Régua da resposta: os mesmos lotes, com "
        "os alvos do prompt também trocados por -100 (o collate do exercício 7.2)."
    )
    report.write()

    regua_livro = create_instruction_loaders(splits, bpe).test
    regua_resposta = create_instruction_loaders(splits, bpe, mask_prompt=True).test

    base = load_pretrained_gpt2(cfg.model_name, device=DEVICE)
    perdas = {"sem ajuste": test_losses(base, regua_livro, regua_resposta)}
    respostas_antes = [
        generate_response(base, bpe, entrada, BEFORE_RESPONSE_TOKENS) for entrada in splits.test[:BEFORE_RESPONSES]
    ]
    del base
    free_memory()

    if rapido:
        ajustado = load_pretrained_gpt2(cfg.model_name, device=DEVICE)  # só para o script rodar
    else:
        ajustado = comum.book_instruction_model().model
    perdas["ajustado (livro)"] = test_losses(ajustado, regua_livro, regua_resposta)
    del ajustado
    free_memory()

    linhas = [
        [nome, f"{p['livro']:.3f}", f"{p['resposta']:.3f}", f"{math.exp(p['resposta']):.1f}"]
        for nome, p in perdas.items()
    ]
    report.table(["modelo", "perda no teste (régua do livro)", "perda só na resposta", "perplexidade na resposta"], linhas)

    respostas_livro = load_responses(comum.RESULTS_DIR / BOOK_RESPONSES_NAME)
    linhas = []
    for entrada, antes, depois in zip(splits.test, respostas_antes, respostas_livro):
        nota_antes = score_response(antes.text, entrada["output"])
        nota_depois = score_response(depois["model_response"], entrada["output"])
        linhas.append(
            [compact(entrada["instruction"] + (f" / {entrada['input']}" if entrada["input"] else ""), 70),
             compact(entrada["output"], 60),
             compact(antes.text, 90), f"{nota_antes.f1:.2f}",
             compact(depois["model_response"], 70), f"{nota_depois.f1:.2f}"]
        )
    report.write(
        f"As {BEFORE_RESPONSES} primeiras entradas do teste. O modelo sem ajuste com no máximo "
        f"{BEFORE_RESPONSE_TOKENS} tokens (ele quase nunca para sozinho); o ajustado, as respostas "
        f"da L14 de [`livro-instrucoes.md`](livro-instrucoes.md). F1 = F1 de palavras contra a "
        "resposta do dataset (ver `avaliacao_instrucoes.py`):"
    )
    report.write()
    report.table(
        ["instrução / input", "resposta do dataset", "sem ajuste", "F1", "ajustado", "F1"],
        linhas,
    )
    pararam = sum(r.stopped for r in respostas_antes)
    report.write(
        f"Das {BEFORE_RESPONSES} respostas do modelo sem ajuste, {pararam} terminaram no "
        f"`<|endoftext|>` antes de {BEFORE_RESPONSE_TOKENS} tokens."
    )
    report.write()
    return perdas


def experiment_i2(report: Report, splits: InstructionSplits, bpe: BPETokenizer, cfg, perdas: dict, rapido: bool) -> None:
    """I2: máscara da instrução."""
    report.write("## I2 - Máscara da instrução (exercício 7.2)")
    report.write()
    report.write(
        "**Pergunta:** o livro não mascara a instrução e deixa a máscara como exercício, citando "
        "um artigo (Shi et al., 2024) em que treinar também sobre a instrução ajudou (p. 223). Com o mesmo "
        "treino, calcular a perda só sobre a resposta muda o que o modelo aprende?"
    )
    report.write()
    mascarado = replace(cfg, mask_prompt=True)
    report.write(
        f"**Configuração:** a do livro (`{cfg.model_name}`, {cfg.num_epochs} épocas, AdamW lr "
        f"{cfg.learning_rate:g}, wd {cfg.weight_decay}, lotes de {cfg.batch_size}, seed {cfg.seed}) "
        "com `mask_prompt=True`: no alvo, as posições que preveem tokens do prompt viram -100, "
        "como na solução do exercício (`targets[:prompt_length - 1] = -100`). Os lotes, a ordem "
        "deles e as entradas são os mesmos do treino do livro; só os alvos mudam."
    )
    report.write()

    torch.manual_seed(cfg.seed)
    normais = create_instruction_loaders(splits, bpe)
    torch.manual_seed(cfg.seed)
    loaders = create_instruction_loaders(splits, bpe, mask_prompt=True)
    v_normal, p_normal = counted_targets(normais.train)
    v_mascara, p_mascara = counted_targets(loaders.train)
    report.write(
        f"Numa época de treino ({thousands(p_normal)} posições), o treino do livro calcula a perda "
        f"sobre {thousands(v_normal)} alvos ({pct(v_normal / p_normal, 1)}); com a máscara, sobre "
        f"{thousands(v_mascara)} ({pct(v_mascara / p_mascara, 1)}). Cada passo de otimização "
        f"passa a ser orientado por {pct(v_mascara / v_normal, 0)} dos alvos de antes -- a "
        "resposta, o cabeçalho `### Response:` e o `<|endoftext|>`."
    )
    report.write()

    run = finetune_instruction(mascarado, loaders, bpe, format_input(splits.validation[0]), DEVICE)
    historico = run.history
    run = run._replace(optimizer=None)
    free_memory()

    linhas = [
        [str(historico.epochs[i]), f"{passo:06d}", f"{historico.train_losses[i]:.3f}", f"{historico.val_losses[i]:.3f}"]
        for i, passo in enumerate(historico.steps)
        if passo % 25 == 0 or i == len(historico.steps) - 1
    ]
    report.write(
        "**Log do treino com a máscara** (a cada 25 passos e o último; perdas só sobre a "
        "resposta, por isso não comparáveis às do log do livro):"
    )
    report.write()
    report.table(["época", "passo", "treino", "validação"], linhas)

    figura, eixo = new_axes(7.0, 3.6)
    curves(eixo, historico, len(loaders.train), SERIES_COLORS[1], kind="loss")
    eixo.set_ylim(bottom=0)
    titulo = "Fine-tuning com a máscara da instrução: perdas só sobre a resposta"
    eixo.set_title(titulo, fontsize=10)
    legend(eixo, loc="best")
    report.figure(save_figure(figura, "instrucoes-mascara-perdas.png"), titulo)
    report.write("Os valores da figura são os de todas as avaliações; a tabela acima mostra uma a cada 25 passos.")
    report.write()

    regua_livro = create_instruction_loaders(splits, bpe).test
    regua_resposta = create_instruction_loaders(splits, bpe, mask_prompt=True).test
    perdas["ajustado com máscara"] = test_losses(run.model, regua_livro, regua_resposta)
    linhas = [
        [nome, f"{p['livro']:.3f}", f"{p['resposta']:.3f}", f"{math.exp(p['resposta']):.1f}"]
        for nome, p in perdas.items()
    ]
    report.write("**Os três modelos no teste, nas mesmas duas réguas:**")
    report.write()
    report.table(["modelo", "perda no teste (régua do livro)", "perda só na resposta", "perplexidade na resposta"], linhas)

    linhas = []
    for epoca, amostra in enumerate(historico.samples, start=1):
        corte = amostra.find("### Response:")
        linhas.append([str(epoca), compact(amostra[corte:] if corte >= 0 else amostra, 120)])
    report.write("**Amostras do fim de cada época** (a partir de `### Response:`):")
    report.write()
    report.table(["época", "amostra"], linhas)

    inicio = time.perf_counter()
    respostas = generate_test_responses(run.model, bpe, splits.test, cfg.response_tokens, log=print)
    segundos = time.perf_counter() - inicio
    caminho = save_responses(comum.RESULTS_DIR / MASKED_RESPONSES_NAME, respostas)
    pararam = sum(r["model_response_stopped"] for r in respostas)
    report.write(
        f"Tempo: {run.seconds / 60:.1f} min de fine-tuning e {segundos / 60:.1f} min para as "
        f"{len(respostas)} respostas do teste ({pararam} terminaram no `<|endoftext|>`), gravadas em "
        f"`resultados/{caminho.name}`. A comparação das respostas com as do modelo do livro está em "
        "[`instrucoes-avaliacao.md`](instrucoes-avaliacao.md). O modelo com a máscara não é gravado."
    )
    report.write()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true",
                        help="GPT-2 small e poucos lotes; resultados numa pasta temporária")
    args = parser.parse_args()
    utf8_console()

    cfg = BOOK_INSTRUCTION_CONFIG
    splits = prepare_instruction_splits()
    bpe = BPETokenizer()
    if args.rapido:
        comum.RESULTS_DIR = Path(tempfile.mkdtemp())
        comum.FIGURES_DIR = comum.RESULTS_DIR / "figuras"
        cfg = replace(cfg, model_name="gpt2-small", num_epochs=1, eval_freq=1, eval_iter=2,
                      sample_tokens=10, response_tokens=20)
        splits = InstructionSplits(splits.train[:24], splits.validation[:16], splits.test[:BEFORE_RESPONSES])
        modelo = load_pretrained_gpt2(cfg.model_name)
        save_responses(comum.RESULTS_DIR / BOOK_RESPONSES_NAME,
                       generate_test_responses(modelo, bpe, splits.test, cfg.response_tokens))
        del modelo

    report = Report(comum.RESULTS_DIR / "instrucoes.md")
    inicio = time.perf_counter()
    report.write("# Sprint 6 - Experimentos do fine-tuning por instruções (Entregável 5)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/instrucao_experimentos.py`. Não editar à mão: rode o script novamente."
    )
    report.write()
    report.write(
        f"Base: `BOOK_INSTRUCTION_CONFIG` ({cfg.model_name}, {cfg.num_epochs} épocas, lr "
        f"{cfg.learning_rate:g}, lotes de {cfg.batch_size}, seed {cfg.seed}), divisão do livro "
        f"({len(splits.train)} / {len(splits.validation)} / {len(splits.test)} entradas), CPU. "
        "O treino de referência e as respostas dele estão em [`livro-instrucoes.md`](livro-instrucoes.md)."
    )
    report.write()
    if args.rapido:
        report.write("**--rapido:** GPT-2 small, 24 entradas de treino, sem o modelo do livro. Números sem valor.")
        report.write()

    perdas = experiment_i1(report, splits, bpe, cfg, args.rapido)
    experiment_i2(report, splits, bpe, cfg, perdas, args.rapido)

    report.write(f"Configuração: `{asdict(cfg)}`.")
    report.write()
    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    report.save()
    print(f"\nRelatório: {report.path}")


if __name__ == "__main__":
    main()
