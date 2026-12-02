"""Valores impressos no livro, com a página de cada um.

Fonte única para os testes que afirmam que o projeto reproduz cada número
(tests/test_book_checkpoints.py e tests/test_book_checkpoints_ch5.py, _ch6.py
e _ch7.py) e para os scripts que publicam a comparação lado a lado
(livro_exemplos.py das Sprints 4, 5 e 6 e livro_instrucoes.py da Sprint 6).
Só dados: nenhuma conta aqui.

Referência: RASCHKA, S. Build a Large Language Model (From Scratch). Manning,
2024. Capítulo 4 inteiro, seções 5.1 a 5.3 e 5.5, capítulos 6 e 7 e apêndice
C (exercícios 4.1, 4.2, 5.1, 5.5, 6.1, 6.2 e 6.3).

Os logits do livro são impressos truncados (três primeiros e três últimos
valores de cada linha, quatro casas). É o que se compara aqui, com tolerância
de meia unidade na quarta casa.
"""

# Seed usada em todos os exemplos do capítulo 4 e da seção 5.3.
BOOK_SEED = 123

# Tolerância para valores impressos com 4 casas decimais.
PRINT_TOLERANCE = 5e-5

# --- Seção 4.1, p. 97-99: o lote de entrada e o esqueleto (DummyGPTModel) ---

BATCH_TEXTS = ("Every effort moves you", "Every day holds a")
BATCH_IDS = [[6109, 3626, 6100, 345], [6109, 1110, 6622, 257]]

# (três primeiros, três últimos) de cada uma das 2 x 4 linhas de logits.
DUMMY_LOGITS = [
    [
        ([-1.2034, 0.3201, -0.7130], [-1.5548, -0.2390, -0.4667]),
        ([-0.1192, 0.4539, -0.4432], [0.2392, 1.3469, 1.2430]),
        ([0.5307, 1.6720, -0.4695], [1.1966, 0.0111, 0.5835]),
        ([0.0139, 1.6755, -0.3388], [1.1586, -0.0435, -1.0400]),
    ],
    [
        ([-1.0908, 0.1798, -0.9484], [-1.6047, 0.2439, -0.4530]),
        ([-0.7860, 0.5581, -0.0610], [0.4835, -0.0077, 1.6621]),
        ([0.3567, 1.2698, -0.6398], [-0.0162, -0.1296, 0.3717]),
        ([-0.2407, -0.7349, -0.5102], [2.0057, -0.3694, 0.1814]),
    ],
]

# --- Seção 4.2, p. 100-104: LayerNorm passo a passo ---

# Saída de nn.Sequential(nn.Linear(5, 6), nn.ReLU()) sobre torch.randn(2, 5).
LAYER_OUTPUT = [
    [0.2260, 0.3470, 0.0000, 0.2216, 0.0000, 0.0000],
    [0.2133, 0.2394, 0.0000, 0.5198, 0.3297, 0.0000],
]
# Média e variância por linha. A variância do livro aqui é a padrão do
# PyTorch (n - 1), não a enviesada da classe LayerNorm.
LAYER_OUTPUT_MEAN = [0.1324, 0.2170]
LAYER_OUTPUT_VAR = [0.0231, 0.0398]
# (out - mean) / sqrt(var), com aquela mesma variância.
LAYER_OUTPUT_NORMALIZED = [
    [0.6159, 1.4126, -0.8719, 0.5872, -0.8719, -0.8719],
    [-0.0189, 0.1121, -1.0876, 1.5173, 0.5647, -1.0876],
]

# --- Seção 4.3, p. 106: o mínimo da GELU ---

# "nonzero gradient for almost all negative values (except at approximately
# x = -0.75)": o ponto em que a curva para de descer.
GELU_MINIMUM_X = -0.75

# --- Seção 4.4, p. 112-113: gradiente médio absoluto por camada ---

# ExampleDeepNeuralNetwork, layer_sizes [3, 3, 3, 3, 3, 1], entrada
# [[1., 0., -1.]], MSE contra 0. Da camada 0 (primeira) à 4 (última).
SHORTCUT_LAYER_SIZES = [3, 3, 3, 3, 3, 1]
SHORTCUT_INPUT = [[1.0, 0.0, -1.0]]
GRADIENTS_WITHOUT_SHORTCUT = [
    0.00020173587836325169,
    0.0001201116101583466,
    0.0007152041653171182,
    0.001398873864673078,
    0.005049646366387606,
]
GRADIENTS_WITH_SHORTCUT = [
    0.22169792652130127,
    0.20694105327129364,
    0.32896995544433594,
    0.2665732502937317,
    1.3258541822433472,
]

# --- Seção 4.5, p. 116 e exercício 4.1 (apêndice C, p. 302) ---

BLOCK_INPUT_SHAPE = (2, 4, 768)
FEED_FORWARD_PARAMS = 4_722_432
ATTENTION_PARAMS = 2_360_064

# --- Seção 4.6, p. 120-122: o GPTModel de 124M ---

GPT_LOGITS = [
    [
        ([0.3613, 0.4222, -0.0711], [0.3483, 0.4661, -0.2838]),
        ([-0.1792, -0.5660, -0.9485], [0.0477, 0.5181, -0.3168]),
        ([0.7120, 0.0332, 0.1085], [0.1018, -0.4327, -0.2553]),
        ([-1.0076, 0.3418, -0.1190], [0.7195, 0.4023, 0.0532]),
    ],
    [
        ([-0.2564, 0.0900, 0.0335], [0.2659, 0.4454, -0.6806]),
        ([0.1230, 0.3653, -0.2074], [0.7705, 0.2710, 0.2246]),
        ([1.0558, 1.0318, -0.2800], [0.6936, 0.3205, -0.3178]),
        ([-0.1565, 0.3926, 0.3288], [1.2630, -0.1858, 0.0388]),
    ],
]
GPT_124M_PARAMS = 163_009_536
GPT_124M_PARAMS_TIED = 124_412_160
GPT_124M_MEGABYTES = "621.83"
EMBEDDING_SHAPE = (50_257, 768)

# --- Exercício 4.2 (apêndice C, p. 302): o livro só imprime o XL ---

GPT2_XL_PARAMS = 1_637_792_000
GPT2_XL_PARAMS_TIED = 1_557_380_800
GPT2_XL_MEGABYTES = "6247.68"

# --- Seção 4.7, p. 125-127: geração gulosa sem treino ---

GENERATION_PROMPT = "Hello, I am"
GENERATION_PROMPT_IDS = [15496, 11, 314, 716]
GENERATION_NEW_TOKENS = 6
GENERATION_OUTPUT_IDS = [15496, 11, 314, 716, 27018, 24086, 47843, 30961, 42348, 7267]
GENERATION_OUTPUT_TEXT = "Hello, I am Featureiman Byeswickattribute argue"

# --- Capítulo 5, seções 5.1 e 5.2: avaliação e treino ---

# O modelo do capítulo é o GPT-2 small com contexto reduzido de 1 024 para 256
# (p. 130), criado com a mesma seed 123.
CH5_CONTEXT_LENGTH = 256

# --- Seção 5.1.1, p. 130-132: geração antes do treino ---

START_CONTEXT = "Every effort moves you"
START_CONTEXT_IDS = [6109, 3626, 6100, 345]  # figura 5.3, p. 131
UNTRAINED_NEW_TOKENS = 10
# O projeto gera "wasnم": o modelo escolhe um token com a letra árabe mim
# (U+0645), que a impressão do livro mostra como "?". O resto coincide letra a
# letra; a comparação troca essa letra por "?".
UNTRAINED_OUTPUT_TEXT = "Every effort moves you rentingetic wasn? refres RexMeCHicular stren"
UNPRINTABLE_IN_BOOK = "م"

# --- Seção 5.1.2, p. 133-140: a perda passo a passo ---

LOSS_INPUTS = [[16833, 3626, 6100], [40, 1107, 588]]  # "every effort moves", "I really like"
LOSS_TARGETS = [[3626, 6100, 345], [1107, 588, 11311]]  # " effort moves you", " really like chocolate"
PROBAS_SHAPE = (2, 3, 50_257)  # p. 134
LOSS_ARGMAX_IDS = [[16657, 339, 42826], [49906, 29669, 41751]]  # p. 134
TARGETS_TEXT_1 = " effort moves you"  # p. 134
OUTPUTS_TEXT_1 = " Armed heNetflix"
# Figura 5.7, p. 137: os três primeiros logits e probabilidades da 1ª posição.
FIRST_LOGITS = [0.1113, -0.1057, -0.3666]
FIRST_PROBAS = [1.8849e-05, 1.5172e-05, 1.1687e-05]
# p. 136: probabilidade dada ao token-alvo em cada posição dos dois textos.
TARGET_PROBAS = [
    [7.4541e-05, 3.1061e-05, 1.1563e-05],
    [1.0337e-05, 5.6776e-05, 4.7559e-06],
]
LOG_PROBAS = [-9.5042, -10.3796, -11.3677, -11.4798, -9.7764, -12.2561]  # p. 137
AVG_LOG_PROBA = -10.7940  # p. 138
CROSS_ENTROPY = 10.7940  # p. 138-139, à mão e por F.cross_entropy
FLAT_LOGITS_SHAPE = (6, 50_257)  # p. 139
FLAT_TARGETS_SHAPE = (6,)
PERPLEXITY = 48_725.8203  # p. 140, torch.exp(loss) em float32

# --- Seção 5.1.3, p. 140-145: perdas de treino e validação ---

VERDICT_CHARS = 20_479  # p. 141
VERDICT_TOKENS = 5_145
TRAIN_RATIO = 0.90  # p. 142
LOADER_BATCH_SIZE = 2  # p. 143
LOADER_BATCH_SHAPE = (2, 256)
TRAIN_BATCHES = 9  # p. 143-144
VAL_BATCHES = 1  # p. 144
# p. 145: o modelo sem treino, em eval(), sobre os loaders inteiros.
INITIAL_TRAIN_LOSS = 10.98758347829183
INITIAL_VAL_LOSS = 10.98110580444336
# O livro imprime 16 algarismos. A perda de treino é a média de 9 perdas de
# lote em float32, e qual sequência cai em qual lote depende do embaralhamento:
# a 7ª casa já sente o arredondamento. 1e-6 separa isso de uma diferença real.
INITIAL_LOSS_TOLERANCE = 1e-6

# --- Seção 5.2, p. 147-150: o treino de 10 épocas ---

LEARNING_RATE = 0.0004  # p. 149
WEIGHT_DECAY = 0.1
NUM_EPOCHS = 10
EVAL_FREQ = 5
EVAL_ITER = 5
SAMPLE_TOKENS = 50  # generate_and_print_sample, p. 148
# As linhas do log que o livro imprime (o resto é omitido com "[...]"):
# passo -> (época, perda de treino, perda de validação), com 3 casas.
TRAINING_LOG = {
    0: (1, 9.781, 9.933),
    5: (1, 8.111, 8.339),
    10: (2, 6.661, 7.048),
    15: (2, 5.961, 6.616),
    80: (9, 0.541, 6.393),
    85: (10, 0.391, 6.452),
}
LOSS_PRINT_TOLERANCE = 5e-4  # meia unidade na 3ª casa
# A amostra gulosa do fim de cada época, com as quebras de linha trocadas por
# espaço. O livro a imprime quebrada em linhas e sem os espaços do fim: a
# comparação ignora a quantidade de espaços.
EPOCH_SAMPLES = {
    1: "Every effort moves you,,,,,,,,,,,,.",
    2: (
        "Every effort moves you, and, and, and, and, and, and, and, and, and, and, and,"
        " and, and, and, and, and, and, and, and, and, and, and,, and, and,"
    ),
    9: (
        'Every effort moves you?"  "Yes--quite insensible to the irony. She wanted'
        ' him vindicated--and by me!"  He laughed again, and threw back the'
        ' window-curtains, I had the donkey. "There were days when I'
    ),
    10: (
        'Every effort moves you know," was one of the axioms he laid down across the'
        " Sevres and silver of an exquisitely appointed luncheon-table, when, on a"
        " later day, I had again run over from Monte Carlo; and Mrs. Gis"
    ),
}
# p. 150: o trecho gerado que o livro procura no conto para mostrar que o
# modelo decorou o texto de treino.
MEMORIZED_SNIPPET = "quite insensible to the irony"
# p. 150, figura 5.12: as duas perdas caem juntas na 1ª época e se separam
# depois da 2ª.
DIVERGENCE_EPOCH = 2

# --- Seção 5.3, p. 152-157 e exercício 5.1 (p. 304): o vocabulário de 9 palavras ---

TOY_VOCAB = ["closer", "every", "effort", "forward", "inches", "moves", "pizza", "toward", "you"]
TOY_LOGITS = [4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79]
TOY_GREEDY_WORD = "forward"
TOY_SAMPLES = 1_000
# Frequências de 1 000 sorteios com seed 123 (p. 153-154). "you" não aparece
# na listagem do livro porque o bincount para no maior ID sorteado (7).
TOY_SAMPLE_COUNTS = {
    "closer": 73,
    "every": 0,
    "effort": 0,
    "forward": 582,
    "inches": 2,
    "moves": 0,
    "pizza": 0,
    "toward": 343,
}
TOY_TEMPERATURES = (1.0, 0.1, 5.0)
# Exercício 5.1: "pizza" sorteado 32 vezes com T = 5; probabilidade real 4,3%.
TOY_PIZZA_COUNT_T5 = 32
TOY_PIZZA_PROBABILITY_T5 = 0.043
TOY_TOP_K = 3
TOY_TOP3_LOGITS = [6.75, 6.28, 4.51]
TOY_TOP3_POSITIONS = [3, 7, 0]
TOY_TOP3_PROBABILITIES = [0.0615, 0.0, 0.0, 0.5775, 0.0, 0.0, 0.0, 0.3610, 0.0]

# --- Seção 5.5, p. 161-167: os pesos do GPT-2 da OpenAI ---

# p. 162: o hparams.json do GPT-2 small.
GPT2_SETTINGS = {"n_vocab": 50257, "n_ctx": 1024, "n_embd": 768, "n_head": 12, "n_layer": 12}
# p. 162-163: a tabela de tokens (wte): o primeiro valor e os três últimos das
# três primeiras e das três últimas linhas. O NumPy imprime cada float32 com o
# menor decimal que o identifica, limitado a 8 casas (por isso -0.1363697 tem 7
# e os outros, 8); a comparação formata o float32 do arquivo do mesmo jeito.
WTE_SHAPE = (50_257, 768)
WTE_PRINTED_ROWS = {
    0: (-0.11010301, [-0.1363697, 0.01506208, 0.04531523]),
    1: (0.04034033, [0.08605453, 0.00253983, 0.04318958]),
    2: (-0.12746179, [0.08991534, -0.12972379, -0.08785918]),
    -3: (-0.04453601, [0.10435229, 0.09783269, -0.06952604]),
    -2: (0.1860082, [-0.09625227, 0.07847701, -0.02245961]),
    -1: (0.05135201, [0.00704835, 0.15519823, 0.12067825]),
}
WTE_PRINT_DECIMALS = 8  # o precision padrão do NumPy
# p. 163: os quatro tamanhos (figura 5.17 e o dicionário model_configs).
GPT2_SIZES = {
    "gpt2-small": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}
# p. 164: o que muda no GPT_CONFIG_124M para receber os pesos.
PRETRAINED_CONTEXT_LENGTH = 1024
PRETRAINED_QKV_BIAS = True
# p. 167: geração com top-k 50 e temperatura 1,5, seed 123, 25 tokens.
PRETRAINED_PROMPT = "Every effort moves you"
PRETRAINED_NEW_TOKENS = 25
PRETRAINED_TOP_K = 50
PRETRAINED_TEMPERATURE = 1.5
PRETRAINED_OUTPUT_TEXT = (
    "Every effort moves you toward finding an ideal new way to practice something!"
    "\n\nWhat makes us want to be on top of that?\n\n"
)
# Exercício 5.5 (apêndice C, p. 305): perdas do GPT-2 small sobre os loaders
# do capítulo 5 (contexto 256, lotes de 2), conjuntos inteiros.
PRETRAINED_TRAIN_LOSS = 3.754748503367106
PRETRAINED_VAL_LOSS = 3.559617757797241

# --- Capítulo 6: fine-tuning para classificação ---

# --- Seção 6.2, p. 172-175: o conjunto de dados ---

SPAM_ROWS = 5_572  # figura 6.5, p. 173
SPAM_COUNTS = {"ham": 4_825, "spam": 747}  # p. 174
BALANCED_COUNTS = {"ham": 747, "spam": 747}  # p. 174
SPAM_LABEL_IDS = {"ham": 0, "spam": 1}  # p. 174
SPAM_SPLIT_FRACTIONS = (0.7, 0.1)  # p. 175: o teste fica com os 20% restantes

# --- Seção 6.3, p. 175-181: padding e DataLoaders ---

PAD_TOKEN = "<|endoftext|>"
PAD_TOKEN_IDS = [50256]  # p. 176
# Figura 6.6, p. 176: três mensagens tokenizadas (antes do padding).
FIGURE_6_6 = {
    "This is the first text message": [1212, 318, 262, 717, 2420, 3275],
    "This is another text message": [1212, 318, 1194, 2420, 3275],
    "This is the third text message, which is very long": [
        1212, 318, 262, 2368, 2420, 3275, 11, 543, 318, 845, 890,
    ],
}
TRAIN_MAX_LENGTH = 120  # p. 178
CLASSIFICATION_BATCH_SIZE = 8  # p. 180
INPUT_BATCH_SHAPE = (8, 120)  # p. 180
LABEL_BATCH_SHAPE = (8,)
SPAM_BATCHES = {"train": 130, "validation": 19, "test": 38}  # p. 181

# --- Seção 6.4, p. 181-183: o modelo pré-treinado antes de qualquer ajuste ---

# p. 182: geração gulosa de 15 tokens.
FT_GREEDY_PROMPT = "Every effort moves you"
FT_GREEDY_NEW_TOKENS = 15
FT_GREEDY_OUTPUT = (
    "Every effort moves you forward.\n\nThe first step is to understand the importance of your work"
)
# p. 183: o modelo só pré-treinado não segue a instrução; repete o pedido.
SPAM_PROMPT = (
    "Is the following text 'spam'? Answer with 'yes' or 'no':"
    " 'You are a winner you have been specially"
    " selected to receive $1000 cash or a $2000 award.'"
)
SPAM_PROMPT_NEW_TOKENS = 23
SPAM_PROMPT_OUTPUT = (
    "Is the following text 'spam'? Answer with 'yes' or 'no': 'You are a winner"
    " you have been specially selected to receive $1000 cash or a $2000 award.'"
    "\n\nThe following text 'spam'? Answer with 'yes' or 'no': 'You are a winner"
)

# --- Seção 6.5, p. 183-190: a cabeça de classificação ---

NUM_CLASSES = 2
HEAD_INPUT_TEXT = "Do you have time"
HEAD_INPUT_IDS = [[5211, 345, 423, 640]]  # p. 188
# p. 188: logits das 2 classes nas 4 posições, com a cabeça sorteada (seed 123).
HEAD_OUTPUTS = [[-1.5854, 0.9904], [-3.7235, 7.4548], [-2.2661, 6.6049], [-3.5983, 3.9902]]
HEAD_PREDICTED_LABEL = 1  # p. 192: o modelo sem ajuste chama a frase de spam

# --- Seção 6.6, p. 190-194: acurácia e perda antes do fine-tuning ---

# p. 193: 10 lotes de cada conjunto, seed 123 imediatamente antes.
INITIAL_ACCURACY_BATCHES = 10
INITIAL_ACCURACIES = {"train": 0.4625, "validation": 0.4500, "test": 0.4875}
# p. 194: 5 lotes, logo depois das acurácias (sem nova seed).
INITIAL_LOSS_BATCHES = 5
INITIAL_CLASSIFICATION_LOSSES = {"train": 2.453, "validation": 2.583, "test": 2.322}
ACCURACY_PRINT_TOLERANCE = 5e-5  # percentuais impressos com 2 casas

# --- Seção 6.7, p. 194-200: o fine-tuning ---

FT_LEARNING_RATE = 5e-5  # p. 197
FT_WEIGHT_DECAY = 0.1
FT_NUM_EPOCHS = 5
FT_EVAL_FREQ = 50
FT_EVAL_ITER = 5
# p. 197: passo -> (época, perda de treino, perda de validação).
FT_TRAINING_LOG = {
    0: (1, 2.153, 2.392),
    50: (1, 0.617, 0.637),
    100: (1, 0.523, 0.557),
    150: (2, 0.561, 0.489),
    200: (2, 0.419, 0.397),
    250: (2, 0.409, 0.353),
    300: (3, 0.333, 0.320),
    350: (3, 0.340, 0.306),
    400: (4, 0.136, 0.200),
    450: (4, 0.153, 0.132),
    500: (4, 0.222, 0.137),
    550: (5, 0.207, 0.143),
    600: (5, 0.083, 0.074),
}
# p. 197: acurácias do fim de cada época (5 lotes de treino e de validação).
FT_EPOCH_ACCURACIES = {
    1: (0.7000, 0.7250),
    2: (0.8250, 0.8500),
    3: (0.9000, 0.9000),
    4: (1.0000, 0.9750),
    5: (1.0000, 0.9750),
}
FT_MINUTES = 5.65  # p. 197, num MacBook Air M3
# p. 200: acurácias sobre os conjuntos inteiros depois do fine-tuning.
FINAL_ACCURACIES = {"train": 0.9721, "validation": 0.9732, "test": 0.9567}

# --- Seção 6.8, p. 200-202: classificar mensagens novas ---

CLASSIFY_EXAMPLES = {
    (
        "You are a winner you have been specially"
        " selected to receive $1000 cash or a $2000 award."
    ): "spam",
    (
        "Hey, just wanted to check if we're still on"
        " for dinner tonight? Let me know!"
    ): "not spam",
}

# --- Exercícios 6.1 a 6.3 (apêndice C, p. 306): acurácia de teste ---

EXERCISE_TEST_ACCURACIES = {
    "6.1": 0.7833,  # padding até 1 024 tokens
    "6.2": 0.9667,  # modelo inteiro treinável
    "6.3": 0.7500,  # primeiro token em vez do último
}

# --- Capítulo 7: fine-tuning por instruções ---

# O log e as respostas do capítulo 7 foram gerados numa GPU A100 (p. 230), e
# não em CPU como os do capítulo 6. A CPU reproduz os valores anteriores ao
# treino na tolerância de impressão, mas as perdas impressas com 16 algarismos
# (p. 230) só batem até a quinta casa; ver tests/test_book_checkpoints_ch7.py.

# --- Seção 7.2, p. 207-210: o conjunto de dados ---

INSTRUCTION_ENTRIES = 1_100  # p. 207
INSTRUCTION_EXAMPLES = {  # p. 208
    50: {
        "instruction": "Identify the correct spelling of the following word.",
        "input": "Ocassion",
        "output": "The correct spelling is 'Occasion.'",
    },
    999: {
        "instruction": "What is an antonym of 'complicated'?",
        "input": "",
        "output": "An antonym of 'complicated' is 'simple'.",
    },
}
# p. 209-210: as mesmas entradas no formato Alpaca, com a resposta esperada.
ALPACA_FORMATTED = {
    50: (
        "Below is an instruction that describes a task. Write a response that appropriately"
        " completes the request.\n\n### Instruction:\nIdentify the correct spelling of the"
        " following word.\n\n### Input:\nOcassion\n\n### Response:\nThe correct spelling is 'Occasion.'"
    ),
    999: (
        "Below is an instruction that describes a task. Write a response that appropriately"
        " completes the request.\n\n### Instruction:\nWhat is an antonym of 'complicated'?"
        "\n\n### Response:\nAn antonym of 'complicated' is 'simple'."
    ),
}
INSTRUCTION_SPLIT_SIZES = {"train": 935, "validation": 55, "test": 110}  # p. 210

# --- Seção 7.3, p. 211-222: lotes, padding e -100 ---

TOY_BATCH = ([0, 1, 2, 3, 4], [5, 6], [7, 8, 9])  # p. 215
TOY_INPUTS = [[0, 1, 2, 3, 4], [5, 6, 50256, 50256, 50256], [7, 8, 9, 50256, 50256]]  # p. 215
TOY_TARGETS_DRAFT = [[1, 2, 3, 4, 50256], [6, 50256, 50256, 50256, 50256], [8, 9, 50256, 50256, 50256]]  # p. 218
TOY_TARGETS = [[1, 2, 3, 4, 50256], [6, 50256, -100, -100, -100], [8, 9, 50256, -100, -100]]  # p. 220-221
# p. 221-222: a cross-entropy ignora o alvo -100.
CE_LOGITS_1 = [[-1.0, 1.0], [-0.5, 1.5]]
CE_TARGETS_1 = [0, 1]
CE_LOSS_1 = 1.1269
CE_LOGITS_2 = [[-1.0, 1.0], [-0.5, 1.5], [-0.5, 1.5]]
CE_TARGETS_2 = [0, 1, 1]
CE_LOSS_2 = 0.7936
CE_TARGETS_3 = [0, 1, -100]  # p. 222: perda igual à CE_LOSS_1

# --- Seção 7.4, p. 223-226: os DataLoaders ---

INSTRUCTION_BATCH_SIZE = 8  # p. 225
INSTRUCTION_ALLOWED_MAX_LENGTH = 1024  # p. 224
# p. 225-226: shapes do loader de treino com seed 123 (o livro corta o meio).
FIRST_TRAIN_BATCH_SHAPES = [(8, 61), (8, 76), (8, 73)]
LAST_TRAIN_BATCH_SHAPES = [(8, 74), (8, 69)]

# --- Seção 7.5, p. 226-229: o GPT-2 medium antes do ajuste ---

INSTRUCTION_MODEL = "gpt2-medium"  # p. 226-227: o small tem capacidade de menos
VAL_0_INSTRUCTION = "Convert the active sentence to passive: 'The chef cooks the meal every day.'"
PRE_FT_NEW_TOKENS = 35  # p. 228
# p. 229: o modelo cria a seção de resposta, mas repete a frase e a instrução.
# A extração do PDF perde as linhas em branco; a comparação é com o espaço
# em branco normalizado.
PRE_FT_RESPONSE = (
    "### Response:\nThe chef cooks the meal every day.\n### Instruction:\n"
    "Convert the active sentence to passive: 'The chef cooks the"
)

# --- Seção 7.6, p. 229-232: o fine-tuning ---

# p. 230: 5 lotes de cada conjunto, seed 123 imediatamente antes.
INSTRUCTION_INITIAL_LOSS_BATCHES = 5
INSTRUCTION_INITIAL_LOSSES = {"train": 3.825908660888672, "validation": 3.7619335651397705}
IT_LEARNING_RATE = 5e-5  # p. 231
IT_WEIGHT_DECAY = 0.1
IT_NUM_EPOCHS = 2
IT_EVAL_FREQ = 5
IT_EVAL_ITER = 5
# p. 231-232: as linhas impressas do log (o livro corta as outras).
IT_TRAINING_LOG = {
    0: (1, 2.637, 2.626),
    5: (1, 1.174, 1.103),
    10: (1, 0.872, 0.944),
    15: (1, 0.857, 0.906),
    115: (1, 0.520, 0.665),
    120: (2, 0.438, 0.670),
    125: (2, 0.453, 0.685),
    130: (2, 0.448, 0.681),
    135: (2, 0.408, 0.677),
    230: (2, 0.300, 0.657),
}
# p. 232: a amostra gulosa de 50 tokens do fim de cada época, a partir de
# format_input(val_data[0]) (espaço em branco normalizado, como o livro imprime).
IT_EPOCH_SAMPLES = {
    1: (
        "Below is an instruction that describes a task. Write a response that appropriately"
        " completes the request. ### Instruction: Convert the active sentence to passive:"
        " 'The chef cooks the meal every day.' ### Response: The meal is prepared every day by"
        " the chef.<|endoftext|>The following is an instruction that describes a task. Write a"
        " response that appropriately completes the request. ### Instruction: Convert the"
        " active sentence to passive:"
    ),
    2: (
        "Below is an instruction that describes a task. Write a response that appropriately"
        " completes the request. ### Instruction: Convert the active sentence to passive:"
        " 'The chef cooks the meal every day.' ### Response: The meal is cooked every day by"
        " the chef.<|endoftext|>The following is an instruction that describes a task. Write a"
        " response that appropriately completes the request. ### Instruction: What is the"
        " capital of the United Kingdom"
    ),
}
IT_MINUTES_A100 = 0.87  # p. 232
IT_MINUTES_M3_CPU = 15.78  # p. 231, tabela de tempos do medium

# --- Seção 7.7, p. 233-238: as respostas do teste ---

IT_RESPONSE_NEW_TOKENS = 256  # p. 234
# p. 235-236: as três primeiras respostas do modelo ajustado.
IT_TEST_RESPONSES = [
    "The car is as fast as a bullet.",
    "The type of cloud associated with thunderstorms is a cumulus cloud.",
    "The author of 'Pride and Prejudice' is Jane Austen.",
]

# --- Seção 7.8, p. 238-246: a nota do juiz (Llama 3 8B no Ollama) ---

JUDGE_AVERAGE_SCORE = 50.32  # p. 246, 110 de 110 notas
# p. 244-245: as notas que o Llama 3 deu às três respostas da p. 235-236 (com
# o prompt que pede justificativa; o livro avisa que o Ollama não é
# totalmente determinístico).
JUDGE_EXAMPLE_SCORES = [85, 40, 95]
