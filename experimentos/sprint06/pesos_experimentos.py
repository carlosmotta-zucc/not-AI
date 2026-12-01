"""Experimentos do carregamento de pesos pré-treinados (Entregável 2).

P1  A correspondência: cada tensor do arquivo da OpenAI, o que acontece com ele
    e onde ele vai parar no GPTModel; contagens e a máscara causal do arquivo.
P2  Aleatório x treinado no conto x pré-treinado: a mesma arquitetura com
    pesos sorteados, treinada 10 épocas no The Verdict (o capítulo 5) e com os
    pesos da OpenAI. Perda, perplexidade e acerto do próximo token no conto e
    em mensagens de SMS, e o texto que cada um gera.
P3  O que cada parte dos pesos carrega: o modelo pré-treinado com UMA peça
    sorteada de novo de cada vez (tabela de tokens, posições, cada bloco,
    normas).
P4  Erros de correspondência: o que acontece quando a tabela erra -- uma
    transposição esquecida, Q e K trocadas, o bias de fora. Alguns erros o
    carregador recusa; outros passam e só aparecem no texto.
P5  Tamanho (exercício 5.6): GPT-2 small (124M) x medium (355M).

Na primeira execução, os pesos do small (523 MB) e do medium (1,4 GB) são
baixados para checkpoints/gpt2/. O treino da P2 leva ~4 min em CPU; o script
inteiro, ~12 min depois dos downloads.

Uso:
    python experimentos/sprint06/pesos_experimentos.py
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comum import (  # noqa: E402
    DEVICE,
    RESULTS_DIR,
    SERIES_COLORS,
    Report,
    compact,
    legend,
    new_axes,
    pct,
    save_figure,
    thousands,
    utf8_console,
)
from src.attention import causal_mask  # noqa: E402
from src.classification import prepare_spam_splits  # noqa: E402
from src.corpus import load_verdict  # noqa: E402
from src.dataset import create_dataloader  # noqa: E402
from src.generation import generate, generate_text, text_to_token_ids, token_ids_to_text  # noqa: E402
from src.model import GPTModel  # noqa: E402
from src.pretrained import (  # noqa: E402
    SafetensorsFile,
    download_gpt2,
    gpt2_weight_map,
    load_gpt2_from_file,
    load_gpt2_weights,
    pretrained_config,
)
from src.tokenizer import BPETokenizer  # noqa: E402
from src.training import (  # noqa: E402
    BOOK_MODEL_CONFIG,
    BOOK_TRAINING_CONFIG,
    create_train_val_loaders,
    perplexity,
    train_gpt,
)

RESULTS_PATH = RESULTS_DIR / "pesos.md"

BOOK_SEED = 123
SAMPLE_SEED = 42
CONTEXT = 256  # o contexto dos loaders do capítulo 5
SMS_MESSAGES = 400  # mensagens ham (fora do balanceamento) no texto de SMS

PROMPTS = ("Every effort moves you", "The meaning of life is", "Machine learning is")
GREEDY_TOKENS = 25


def next_token_metrics(model: GPTModel, loader: DataLoader) -> tuple[float, float]:
    """(perda média por token, acerto top-1 do próximo token) sobre o loader inteiro."""
    model.eval()
    soma, acertos, tokens = 0.0, 0, 0
    with torch.no_grad():
        for entradas, alvos in loader:
            logits = model(entradas.to(DEVICE))
            soma += F.cross_entropy(logits.flatten(0, 1), alvos.flatten(), reduction="sum").item()
            acertos += int((logits.argmax(dim=-1) == alvos).sum())
            tokens += alvos.numel()
    return soma / tokens, acertos / tokens


class Corpora:
    """Os três textos de avaliação, em lotes de 2 x 256 sem sobreposição."""

    def __init__(self, bpe: BPETokenizer) -> None:
        self.verdict_train, self.verdict_val = create_train_val_loaders(
            load_verdict(), bpe, context_length=CONTEXT, batch_size=2
        )
        ham = prepare_spam_splits().unused_ham[:SMS_MESSAGES]
        self.sms_text = "\n".join(e.text for e in ham)
        self.sms = create_dataloader(
            self.sms_text, bpe, context_length=CONTEXT, stride=CONTEXT, batch_size=2, shuffle=False, drop_last=False
        )
        self.loaders = {
            "The Verdict - treino": self.verdict_train,
            "The Verdict - validação": self.verdict_val,
            "SMS (ham)": self.sms,
        }

    def tokens(self, name: str) -> int:
        return sum(alvos.numel() for _, alvos in self.loaders[name])


def experiment_p1(report: Report, path: Path) -> None:
    report.write("## P1 - A correspondência entre o arquivo da OpenAI e o GPTModel")
    report.write()
    report.write(
        "**Pergunta:** como cada tensor publicado pela OpenAI chega a um "
        "parâmetro do `GPTModel` da Sprint 4? A tabela é a de "
        "`gpt2_weight_map(12)`, mostrada para as peças globais e para o bloco 0 "
        "(os outros 11 blocos repetem o bloco 0 trocando o índice)."
    )
    report.write()

    cfg = pretrained_config("gpt2-small")
    modelo = GPTModel(cfg)
    parametros = dict(modelo.named_parameters())
    tabela = gpt2_weight_map(cfg.n_layers)

    with SafetensorsFile(path) as arquivo:
        nomes = list(arquivo)
        linhas = []
        for linha in tabela:
            if linha.source.startswith("h.") and not linha.source.startswith("h.0."):
                continue
            linhas.append(
                [
                    f"`{linha.source}`",
                    str(arquivo.shape(linha.source)),
                    linha.operation,
                    f"`{linha.target}`",
                    str(tuple(parametros[linha.target].shape)),
                ]
            )
        report.table(["no arquivo", "shape", "operação", "no GPTModel", "shape"], linhas)

        mascaras = [n for n in nomes if n.endswith(".attn.bias")]
        iguais = all(
            torch.equal(arquivo[n][0, 0].bool(), ~causal_mask(cfg.context_length)) for n in mascaras
        )
        valores_arquivo = sum(arquivo.numel(n) for n in nomes if n not in mascaras)

    inicio = time.perf_counter()
    with SafetensorsFile(path) as arquivo:
        relatorio = load_gpt2_weights(modelo, arquivo)
    segundos = time.perf_counter() - inicio
    transpostas = sum(linha.transpose for linha in tabela)
    fatias = sum(linha.qkv_part is not None for linha in tabela)

    report.table(
        ["grandeza", "valor"],
        [
            ["tamanho do arquivo", f"{path.stat().st_size / 2**20:.0f} MB"],
            ["tensores no arquivo", f"{len(nomes)} ({len(nomes) - len(mascaras)} pesos + {len(mascaras)} máscaras causais)"],
            ["linhas da tabela (parâmetros do GPTModel)", f"{len(tabela)} (= {len(parametros)} parâmetros)"],
            ["linhas com transposição", str(transpostas)],
            ["linhas que pegam um terço do c_attn", f"{fatias} (Q, K e V: peso e bias, 12 blocos)"],
            ["valores lidos do arquivo", thousands(valores_arquivo)],
            ["valores escritos no modelo", thousands(relatorio.parameters_loaded)],
            ["diferença (tabela de tokens copiada para a cabeça)", thousands(relatorio.parameters_loaded - valores_arquivo)],
            ["máscaras do arquivo iguais à causal_mask da Sprint 3", "sim" if iguais else "**não**"],
            ["tempo de carga (ler o arquivo e copiar)", f"{segundos:.1f} s"],
        ],
    )
    report.write(
        "A máscara do arquivo usa a convenção oposta à do projeto (1 = pode "
        "atender; na Sprint 3, `True` = bloqueado): as duas coincidem depois de "
        "negar uma delas. Ela não é peso -- nada nela é aprendido --, e o "
        "`GPTModel` a recria como buffer; por isso é ignorada na carga."
    )
    report.write()


def experiment_p2(report: Report, corpora: Corpora, bpe: BPETokenizer, pretrained: GPTModel) -> dict[str, GPTModel]:
    report.write("## P2 - Aleatório x treinado no conto x pré-treinado")
    report.write()
    report.write(
        "**Pergunta:** o que os pesos da OpenAI dão que o treino da Sprint 5 não "
        "dá? Três estados da mesma arquitetura (GPT-2 small):"
    )
    report.write()
    report.write(
        "- **aleatório**: `GPTModel(pretrained_config('gpt2-small'))` com seed 123, sem treino;\n"
        "- **treinado no conto**: o treino do capítulo 5 (`BOOK_MODEL_CONFIG`, "
        "`BOOK_TRAINING_CONFIG`: 10 épocas sobre 90% do The Verdict, ~4 600 tokens);\n"
        "- **pré-treinado**: os pesos da OpenAI (WebText, ~40 GB de texto da web), sem nenhum ajuste."
    )
    report.write()
    report.write(
        f"Avaliação em lotes de 2 x {CONTEXT} tokens sem sobreposição: o treino e a "
        "validação do conto (os loaders do capítulo 5) e um texto que nenhum dos "
        f"três viu, {SMS_MESSAGES} mensagens de SMS legítimas "
        f"({thousands(corpora.tokens('SMS (ham)'))} tokens)."
    )
    report.write()

    torch.manual_seed(BOOK_SEED)
    aleatorio = GPTModel(pretrained_config("gpt2-small")).eval()
    inicio = time.perf_counter()
    conto = train_gpt(BOOK_MODEL_CONFIG, BOOK_TRAINING_CONFIG, load_verdict(), bpe, DEVICE, log=None).model.eval()
    treino_s = time.perf_counter() - inicio
    modelos = {"aleatório": aleatorio, "treinado no conto": conto, "pré-treinado": pretrained}

    linhas = []
    medidas = {}
    for nome, modelo in modelos.items():
        for corpus, loader in corpora.loaders.items():
            perda, acerto = next_token_metrics(modelo, loader)
            medidas[(nome, corpus)] = perda
            ppl = perplexity(perda)
            ppl_txt = f"{ppl:.2f}".replace(".", ",") if ppl < 100 else thousands(round(ppl))
            linhas.append([nome, corpus, f"{perda:.3f}", ppl_txt, pct(acerto, 1)])
    report.table(["modelo", "texto", "perda", "perplexidade", "acerto do próximo token"], linhas)
    report.write(f"O treino no conto levou {treino_s / 60:.1f} min.")
    report.write()

    figura, eixo = new_axes(7.0, 3.6)
    corpora_nomes = list(corpora.loaders)
    largura = 0.26
    for i, (cor, nome) in enumerate(zip(SERIES_COLORS, modelos)):
        xs = [j + (i - 1) * largura for j in range(len(corpora_nomes))]
        eixo.bar(xs, [medidas[(nome, c)] for c in corpora_nomes], width=largura, color=cor, label=nome)
    eixo.set_xticks(range(len(corpora_nomes)), corpora_nomes)
    eixo.set_ylabel("perda (cross-entropy, nats)")
    eixo.set_title("Perda por texto e por estado dos pesos", fontsize=10)
    legend(eixo, loc="upper left")
    report.figure(save_figure(figura, "pesos-estados.png"), "Perda por texto e estado dos pesos")
    report.write("Os valores da figura são os da coluna \"perda\" da tabela acima.")
    report.write()

    linhas = []
    for prompt in PROMPTS:
        for nome, modelo in modelos.items():
            gulosa = generate_text(modelo, bpe, prompt, GREEDY_TOKENS)
            amostra = generate_text(
                modelo, bpe, prompt, GREEDY_TOKENS, temperature=1.0, top_k=50,
                generator=torch.Generator().manual_seed(SAMPLE_SEED),
            )
            linhas.append([f"`{prompt}`", nome, f"`{compact(gulosa)}`", f"`{compact(amostra)}`"])
    report.write(
        f"**Texto gerado** ({GREEDY_TOKENS} tokens; gulosa, e amostragem com top-k 50 "
        f"e temperatura 1 com gerador de seed {SAMPLE_SEED}):"
    )
    report.write()
    report.table(["contexto", "modelo", "gulosa", "amostragem"], linhas)
    return modelos


def experiment_p3(report: Report, corpora: Corpora, path: Path, pretrained: GPTModel) -> None:
    report.write("## P3 - O que cada parte dos pesos carrega")
    report.write()
    report.write(
        "**Pergunta:** o conhecimento do modelo está espalhado por igual? O "
        "modelo pré-treinado com UMA peça trocada pelos valores que ela teria num "
        "modelo recém-criado (seed 123): os sorteios da inicialização para "
        "embeddings e blocos, e scale 1 / shift 0 para as normas."
    )
    report.write()
    torch.manual_seed(BOOK_SEED)
    sorteado = dict(GPTModel(pretrained_config("gpt2-small")).named_parameters())
    referencia = {c: next_token_metrics(pretrained, corpora.loaders[c])[0] for c in ("The Verdict - validação", "SMS (ham)")}

    pecas = {
        "tabela de tokens (wte)": ("embedding.token_embedding.",),
        "posições (wpe)": ("embedding.positional_embedding.",),
        **{f"bloco {i}": (f"trf_blocks.{i}.",) for i in range(12)},
        "todas as normas dos blocos": tuple(f"trf_blocks.{i}.norm" for i in range(12)),
        "norma final": ("final_norm.",),
        "cabeça de saída": ("out_head.",),
    }
    linhas, deltas = [], []
    for nome, prefixos in pecas.items():
        modelo = load_gpt2_from_file(path, pretrained_config("gpt2-small"), DEVICE)
        with torch.no_grad():
            for param_nome, parametro in modelo.named_parameters():
                if param_nome.startswith(prefixos):
                    parametro.copy_(sorteado[param_nome])
        perdas = {c: next_token_metrics(modelo, corpora.loaders[c])[0] for c in referencia}
        delta_sms = perdas["SMS (ham)"] - referencia["SMS (ham)"]
        deltas.append((nome, delta_sms))
        linhas.append(
            [nome] + [f"{perdas[c]:.3f} ({perdas[c] - referencia[c]:+.3f})" for c in referencia]
        )
        del modelo
    report.table(
        ["peça sorteada de novo", "The Verdict - validação (variação)", "SMS (variação)"],
        [["nenhuma (pré-treinado)"] + [f"{referencia[c]:.3f}" for c in referencia]] + linhas,
    )

    figura, eixo = new_axes(7.5, 3.8)
    nomes = [n for n, _ in deltas]
    eixo.barh(range(len(nomes)), [d for _, d in deltas], color=SERIES_COLORS[0])
    eixo.set_yticks(range(len(nomes)), nomes, fontsize=8)
    eixo.invert_yaxis()
    eixo.set_xlabel("aumento da perda no texto de SMS (nats)")
    eixo.set_title("Quanto a perda sobe quando cada peça volta a ser aleatória", fontsize=10)
    report.figure(save_figure(figura, "pesos-ablacao.png"), "Aumento da perda por peça sorteada de novo")
    report.write("Os valores da figura são os da coluna \"SMS (variação)\" acima.")
    report.write()


def experiment_p4(report: Report, corpora: Corpora, path: Path, bpe: BPETokenizer) -> None:
    report.write("## P4 - Erros de correspondência")
    report.write()
    report.write(
        "**Pergunta:** o livro diz que um erro na carga apareceria como texto "
        "incoerente (p. 166). Que erros o carregador recusa sozinho, e quais "
        "passam calados? Cada linha é a carga correta seguida de UM erro."
    )
    report.write()

    def transpor_c_proj(modelo):
        for bloco in modelo.trf_blocks:
            bloco.att.out_proj.weight.copy_(bloco.att.out_proj.weight.T.clone())

    def trocar(a: str, b: str):
        def aplicar(modelo):
            for bloco in modelo.trf_blocks:
                pa, pb = getattr(bloco.att, a), getattr(bloco.att, b)
                for nome in ("weight", "bias"):
                    x, y = getattr(pa, nome), getattr(pb, nome)
                    copia = x.detach().clone()
                    x.copy_(y)
                    y.copy_(copia)
        return aplicar

    def sem_bias_qkv(modelo):
        for bloco in modelo.trf_blocks:
            for nome in ("W_query", "W_key", "W_value"):
                getattr(bloco.att, nome).bias.zero_()

    def normas_padrao(modelo):
        for nome, modulo in modelo.named_modules():
            if nome.endswith(("norm1", "norm2")) or nome == "final_norm":
                modulo.scale.fill_(1.0)
                modulo.shift.zero_()

    def cabeca_sorteada(modelo):
        torch.manual_seed(BOOK_SEED)
        torch.nn.init.kaiming_uniform_(modelo.out_head.weight, a=5**0.5)

    silenciosos = {
        "nenhum (carga correta)": lambda modelo: None,
        "c_proj da atenção sem transpor (matriz quadrada)": transpor_c_proj,
        "Q e K trocadas": trocar("W_query", "W_key"),
        "K e V trocadas": trocar("W_key", "W_value"),
        "bias de Q, K e V de fora (zerado)": sem_bias_qkv,
        "LayerNorms de fora (scale 1, shift 0)": normas_padrao,
        "cabeça sorteada em vez da cópia de wte": cabeca_sorteada,
    }
    linhas = []
    for nome, erro in silenciosos.items():
        modelo = load_gpt2_from_file(path, pretrained_config("gpt2-small"), DEVICE)
        with torch.no_grad():
            erro(modelo)
        perda_val = next_token_metrics(modelo, corpora.verdict_val)[0]
        perda_sms = next_token_metrics(modelo, corpora.sms)[0]
        texto = generate_text(modelo, bpe, PROMPTS[0], 15)
        linhas.append([nome, "não", f"{perda_val:.3f}", f"{perda_sms:.3f}", f"`{compact(texto)}`"])
        del modelo

    # Erros que o carregador recusa: o arquivo é mexido antes da carga.
    with SafetensorsFile(path) as arquivo:
        pesos = {n: arquivo[n] for n in arquivo}
    recusados = {
        "c_fc da FeedForward sem transpor": lambda p: {**p, "h.0.mlp.c_fc.weight": p["h.0.mlp.c_fc.weight"].T.contiguous()},
        "um bloco a menos no arquivo": lambda p: {n: t for n, t in p.items() if not n.startswith("h.11.")},
        "tensor a mais no arquivo (lm_head)": lambda p: {**p, "lm_head.weight": p["wte.weight"]},
    }
    for nome, mexer in recusados.items():
        try:
            load_gpt2_weights(GPTModel(pretrained_config("gpt2-small")), mexer(pesos))
            mensagem = "**aceito**"
        except ValueError as erro:
            mensagem = compact(str(erro).splitlines()[-1].strip(), 110)
        linhas.append([nome, "sim", "-", "-", mensagem])
    try:
        load_gpt2_weights(GPTModel(BOOK_MODEL_CONFIG), pesos)
        mensagem = "**aceito**"
    except ValueError as erro:
        mensagem = compact(" / ".join(l.strip() for l in str(erro).splitlines()[1:]), 110)
    linhas.append(["modelo com a configuração do capítulo 5 (contexto 256, sem bias)", "sim", "-", "-", mensagem])
    del pesos

    report.table(
        ["erro", "recusado na carga", "perda: Verdict val.", "perda: SMS", "texto gerado (gulosa, 15 tokens) ou mensagem de erro"],
        linhas,
    )


def experiment_p5(report: Report, corpora: Corpora, bpe: BPETokenizer) -> None:
    report.write("## P5 - Tamanho: GPT-2 small x medium (exercício 5.6)")
    report.write()
    report.write(
        "**Pergunta:** o que muda ao trocar o tamanho? O código é o mesmo -- só o "
        "nome passado a `load_pretrained_gpt2` --, e a tabela de correspondência "
        "cresce com o número de blocos."
    )
    report.write()
    linhas, textos = [], []
    for nome in ("gpt2-small", "gpt2-medium"):
        caminho = download_gpt2(nome)
        inicio = time.perf_counter()
        modelo = load_gpt2_from_file(caminho, pretrained_config(nome), DEVICE)
        carga = time.perf_counter() - inicio

        ids = text_to_token_ids(PROMPTS[0], bpe)
        generate(modelo, ids, 2)  # aquecimento
        inicio = time.perf_counter()
        saida = generate(modelo, ids, GREEDY_TOKENS)
        por_token = (time.perf_counter() - inicio) / GREEDY_TOKENS

        perdas = [next_token_metrics(modelo, corpora.loaders[c])[0] for c in ("The Verdict - validação", "SMS (ham)")]
        cfg = modelo.cfg
        linhas.append(
            [
                nome,
                f"{cfg.n_layers} / {cfg.emb_dim} / {cfg.n_heads}",
                thousands(modelo.parameter_count()),
                f"{caminho.stat().st_size / 2**20:.0f} MB",
                str(len(gpt2_weight_map(cfg.n_layers))),
                f"{carga:.1f} s",
                f"{1000 * por_token:.0f} ms",
                f"{perdas[0]:.3f}",
                f"{perdas[1]:.3f}",
            ]
        )
        textos.append([nome, f"`{compact(token_ids_to_text(saida, bpe))}`"])
        del modelo
    report.table(
        ["modelo", "blocos / emb_dim / cabeças", "parâmetros", "arquivo", "linhas da tabela", "carga",
         "por token gerado", "perda: Verdict val.", "perda: SMS"],
        linhas,
    )
    report.table(["modelo", f"geração gulosa ({GREEDY_TOKENS} tokens)"], textos)


def main() -> None:
    utf8_console()
    report = Report(RESULTS_PATH)
    inicio = time.perf_counter()
    bpe = BPETokenizer()

    report.write("# Sprint 6 - Experimentos do carregamento de pesos pré-treinados (Entregável 2)")
    report.write()
    report.write(
        "Gerado por `experimentos/sprint06/pesos_experimentos.py`. Não editar à mão: rode o script novamente."
    )
    report.write()

    caminho = download_gpt2("gpt2-small")
    corpora = Corpora(bpe)
    pretrained = load_gpt2_from_file(caminho, pretrained_config("gpt2-small"), DEVICE)

    experiment_p1(report, caminho)
    experiment_p2(report, corpora, bpe, pretrained)
    experiment_p3(report, corpora, caminho, pretrained)
    experiment_p4(report, corpora, caminho, bpe)
    del pretrained
    experiment_p5(report, corpora, bpe)

    report.write(f"Tempo total do script: {(time.perf_counter() - inicio) / 60:.1f} min.")
    report.save()


if __name__ == "__main__":
    main()
