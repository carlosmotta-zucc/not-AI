"""Demonstração do modelo final: o pipeline do projeto inteiro, de ponta a ponta.

O modelo final é um assistente que segue instruções em inglês: o GPTModel
implementado nas Sprints 2 a 4, com os pesos pré-treinados do GPT-2 medium
(Sprint 6, Entregável 2) e ajustado por instruções com o laço de treino da
Sprint 5 (Entregável 5). A mesma base, com o fine-tuning do capítulo 6, vira
um classificador de spam (Entregáveis 3 e 4).

Este script mostra cada etapa com o modelo final, dizendo de que sprint ela
vem:

    1. texto -> tokens -> Token IDs                         (Sprint 2, src/tokenizer)
    2. Token IDs -> embeddings -> atenção -> blocos -> logits (Sprints 2-4, src/embeddings,
                                                               src/attention, src/transformer, src/model)
    3. logits -> probabilidades do próximo token            (Sprints 4-5, src/generation)
    4. a resposta do assistente, gerada token a token       (Sprint 6, src/instruction)
    5. a classificação de mensagens                          (Sprint 6, src/classification)

Os dois modelos ajustados não são versionados (1,6 GB e 0,5 GB). Se faltarem,
o script diz qual comando os grava e mostra o que for possível sem eles:

    python experimentos/sprint06/rodar_instrucoes.py   # o assistente (~1 h em CPU)
    python experimentos/sprint06/livro_exemplos.py     # o classificador (~12 min)

Com --salvar, a saída também vai para experimentos/sprint06/resultados/demo.md,
para a demonstração ficar visível no repositório sem precisar rodar nada.

Uso:
    python demo.py
    python demo.py --instrucao "Translate 'thank you' into Spanish."
    python demo.py --instrucao "Rewrite the sentence in passive voice." --entrada "The cat chased the mouse."
    python demo.py --mensagem "You won a free cruise! Reply YES to claim."
    python demo.py --salvar
"""

import argparse
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import classify_text, load_classifier  # noqa: E402
from src.generation import next_token_probabilities, text_to_token_ids  # noqa: E402
from src.instruction import RESPONSE_HEADER, format_input, generate_response, load_instruction_model  # noqa: E402
from src.tokenizer import BPETokenizer  # noqa: E402

CHECKPOINTS = PROJECT_ROOT / "checkpoints"
ASSISTANT_PATH = CHECKPOINTS / "sprint06-instrucoes-gpt2-medium.pth"
CLASSIFIER_PATH = CHECKPOINTS / "sprint06-classificador-spam.pth"
REPORT_PATH = PROJECT_ROOT / "experimentos" / "sprint06" / "resultados" / "demo.md"

# Exemplos padrão. Nenhuma das instruções está no conjunto de treino do ajuste;
# as mensagens são as da avaliação do classificador (Entregável 4, A6).
DEFAULT_INSTRUCTIONS = [
    {"instruction": "What is the capital of Denmark?", "input": ""},
    {"instruction": "What is the plural of 'mouse'?", "input": ""},
    {"instruction": "Correct the spelling of the following word.", "input": "recieve"},
    {"instruction": "Give a synonym for 'happy'.", "input": ""},
    {"instruction": "Give a synonym for 'sad'.", "input": ""},
    {"instruction": "Rewrite the sentence in passive voice.", "input": "The cat chased the mouse."},
    {"instruction": "Translate 'thank you' into Spanish.", "input": ""},
]
DEFAULT_MESSAGES = [
    "Congratulations! Your number was selected for a FREE cruise. Reply YES to claim now.",
    "Can you pick up some milk on your way home?",
    "URGENT: your bank account has been suspended. Verify your details at secure-login.example.com",
    "I'm free tonight if you want to grab a pizza",
]
TOP_NEXT_TOKENS = 5


def percent(value: float) -> str:
    """Probabilidade como percentual com vírgula; abaixo de 0,1%, em notação científica."""
    if value < 1e-3:
        return f"{100 * value:.1e}%".replace(".", ",")
    return f"{100 * value:.1f}%".replace(".", ",")


def cell(text: str) -> str:
    """Texto numa célula de tabela markdown: quebras viram espaço, `|` é escapado."""
    return text.replace("\n", " ").replace("|", "\\|").strip()


class Output:
    """Imprime no terminal e, se pedido, acumula o mesmo texto em markdown."""

    def __init__(self) -> None:
        self.lines: list[str] = []

    def __call__(self, line: str = "") -> None:
        print(line)
        self.lines.append(line)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def show_pipeline(out: Output, model, tokenizer: BPETokenizer, entry: dict) -> None:
    """Etapas 1 a 3: o prompt atravessa o modelo peça por peça."""
    # Até o cabeçalho da resposta: o passo 3 mostra a escolha da primeira
    # palavra da resposta, e não a quebra de linha que antecede o cabeçalho.
    prompt = format_input(entry) + RESPONSE_HEADER
    ids = text_to_token_ids(prompt, tokenizer)
    tokens = tokenizer.tokenize(prompt)
    cfg = model.cfg

    out("## 1. Texto → tokens → Token IDs (Sprint 2)")
    out()
    out(
        f"A primeira instrução, no formato Alpaca do capítulo 7 e terminada no cabeçalho `### Response:`, "
        f"vira {len(tokens)} tokens do BPE do GPT-2. Os 12 últimos:"
    )
    out()
    out("| token | Token ID |")
    out("| ----- | -------- |")
    for token, token_id in zip(tokens[-12:], ids[0, -12:].tolist()):
        visivel = token.replace("\n", "\\n")
        out(f"| `{visivel}` | {token_id} |")
    out()

    out("## 2. Token IDs → embeddings → atenção → blocos → logits (Sprints 2 a 4)")
    out()
    with torch.no_grad():
        x = model.embedding(ids)
        _, weights = model.trf_blocks[0].att(model.trf_blocks[0].norm1(x))
        h = model.trf_blocks(x)
        logits = model.out_head(model.final_norm(h))
    out("| etapa | componente do projeto | shape |")
    out("| ----- | --------------------- | ----- |")
    out(f"| Token IDs | `BPETokenizer` | {tuple(ids.shape)} |")
    out(f"| embeddings de token + posição | `InputEmbedding` | {tuple(x.shape)} |")
    out(f"| pesos de atenção do bloco 0 ({cfg.n_heads} cabeças, máscara causal) | `MultiHeadAttention` | {tuple(weights.shape)} |")
    out(f"| saída dos {cfg.n_layers} blocos | `TransformerBlock` × {cfg.n_layers} | {tuple(h.shape)} |")
    out(f"| logits (um por token do vocabulário) | `GPTModel.out_head` | {tuple(logits.shape)} |")
    out()
    parametros = f"{model.parameter_count():,}".replace(",", " ")
    out(
        f"Modelo: `GPTModel` com `emb_dim` {cfg.emb_dim}, {cfg.n_heads} cabeças, {cfg.n_layers} blocos e "
        f"contexto {cfg.context_length} — {parametros} parâmetros, com os pesos do GPT-2 medium ajustados por instruções."
    )
    out()

    out("## 3. Logits → próximo token (Sprints 4 e 5)")
    out()
    probabilities = next_token_probabilities(logits[0, -1])
    top = torch.topk(probabilities, TOP_NEXT_TOKENS)
    out(f"Os {TOP_NEXT_TOKENS} tokens mais prováveis para começar a resposta:")
    out()
    out("| token | probabilidade |")
    out("| ----- | ------------- |")
    for p, token_id in zip(top.values.tolist(), top.indices.tolist()):
        texto = tokenizer.decode([token_id]).replace("\n", "\\n")
        out(f"| `{texto}` | {percent(p)} |")
    out()
    out(
        "A geração repete este passo — escolhe um token, anexa ao contexto, roda o modelo de novo — "
        "até o modelo produzir o `<|endoftext|>`."
    )
    out()


def show_assistant(out: Output, model, tokenizer: BPETokenizer, entries: list[dict]) -> None:
    """Etapa 4: respostas do assistente."""
    out("## 4. O assistente responde (Sprint 6, Entregável 5)")
    out()
    out("| instrução | entrada | resposta do modelo | parou sozinho | tempo |")
    out("| --------- | ------- | ------------------ | ------------- | ----- |")
    for entry in entries:
        inicio = time.perf_counter()
        resposta = generate_response(model, tokenizer, entry)
        segundos = time.perf_counter() - inicio
        out(
            f"| {cell(entry['instruction'])} | {cell(entry['input']) or '—'} | {cell(resposta.text)} | "
            f"{'sim' if resposta.stopped else 'não'} | {f'{segundos:.1f}'.replace('.', ',')} s |"
        )
    out()
    out(
        "Respostas gulosas: a mesma instrução dá sempre a mesma resposta. O ajuste ensina o formato e "
        "quando parar; o conteúdo vem do pré-treino do GPT-2 medium, e pode estar errado com a forma certa — "
        "sobretudo em tarefas que pedem transformar a frase e em outras línguas, que o GPT-2 quase não viu. "
        "Nenhuma destas instruções está no conjunto de treino do ajuste."
    )
    out()


def show_classifier(out: Output, tokenizer: BPETokenizer, messages: list[str]) -> None:
    """Etapa 5: o classificador de spam."""
    out("## 5. O classificador de spam (Sprint 6, Entregáveis 3 e 4)")
    out()
    if not CLASSIFIER_PATH.exists():
        out(
            f"`{CLASSIFIER_PATH.relative_to(PROJECT_ROOT).as_posix()}` não existe. "
            "Grave-o com `python experimentos/sprint06/livro_exemplos.py` (~12 min)."
        )
        out()
        return
    classificador = load_classifier(CLASSIFIER_PATH)
    out("| mensagem | classe | confiança |")
    out("| -------- | ------ | --------- |")
    for mensagem in messages:
        classe, confianca = classify_text(classificador.model, tokenizer, mensagem, classificador.max_length)
        out(f"| {cell(mensagem)} | {classe} | {percent(confianca)} |")
    out()
    out(
        "O mesmo corpo de GPT, com a cabeça de 50 257 saídas trocada por uma de 2 e só o topo da pilha "
        "ajustado: 95,67% de acerto no teste do capítulo 6."
    )
    out()


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstração do modelo final do projeto.")
    parser.add_argument("--instrucao", help="uma instrução em inglês para o assistente")
    parser.add_argument("--entrada", default="", help="a entrada opcional da instrução")
    parser.add_argument("--mensagem", action="append", help="uma mensagem para o classificador (pode repetir)")
    parser.add_argument("--salvar", action="store_true", help=f"grava a saída em {REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    entries = [{"instruction": args.instrucao, "input": args.entrada}] if args.instrucao else DEFAULT_INSTRUCTIONS
    messages = args.mensagem or DEFAULT_MESSAGES
    tokenizer = BPETokenizer()
    out = Output()

    out("# Demonstração do modelo final")
    out()
    out(
        "Gerado por `python demo.py --salvar`. Não editar à mão: rode o script novamente. O modelo final é um assistente que segue instruções em inglês: o `GPTModel` "
        "implementado no projeto, com os pesos pré-treinados do GPT-2 medium, ajustado por instruções. "
        "Abaixo, o caminho de uma instrução pelo pipeline inteiro, e as duas adaptações do modelo em uso."
    )
    out()

    if not ASSISTANT_PATH.exists():
        out(
            f"`{ASSISTANT_PATH.relative_to(PROJECT_ROOT).as_posix()}` não existe. Grave-o com "
            "`python experimentos/sprint06/rodar_instrucoes.py` (~1 h em CPU; reserva ~11,5 GB de RAM)."
        )
        out()
    else:
        assistente = load_instruction_model(ASSISTANT_PATH)
        show_pipeline(out, assistente.model, tokenizer, entries[0])
        show_assistant(out, assistente.model, tokenizer, entries)
        del assistente

    show_classifier(out, tokenizer, messages)

    if args.salvar:
        out.save(REPORT_PATH)
        print(f"Gravado em {REPORT_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
