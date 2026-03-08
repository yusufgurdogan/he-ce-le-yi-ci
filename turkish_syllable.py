"""
Turkish Syllable Counter — Hand-Crafted Transformer Weights

A tiny 1-layer Qwen3 transformer (~436 parameters) with hand-designed weights
that counts syllables in Turkish words.

In Turkish, syllable count = number of vowels. This model counts vowels using
a fundamentally different attention pattern from all other models in this repo.

Key innovation: UNIFORM ATTENTION for counting.
While other models use sharp recency-biased attention (via tuned RoPE) to find
the LAST vowel or character, this model deliberately creates FLAT attention by
setting Q and K projections to zero. When all QK scores are zero, softmax yields
exactly 1/L for every position — a perfect uniform average.

V reads each position's vowel flag (+1 for vowels, 0 otherwise), so the attention
output = #vowels/L. Since L is fixed via left-padding, the LM head classifies
this fraction into the correct count using a quadratic logit scheme:
  logit_c = 2c·V - c²   (maximized exactly at c = V = #vowels)

Architecture:     1 layer, hidden_size=4, head_dim=4, 1 attention head, SwiGLU MLP (inactive)
Parameters:       436 total (embedding: 164, attention+norms: 104, lm_head: 164)
Vocabulary:       41 tokens (29 Turkish letters + PAD + QUERY + 10 syllable classes)
Syllable range:   1-10
Max word length:  20 characters
"""

import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ── Architecture constants ──────────────────────────────────────────────────────

MODEL_LAYERS = 1
MODEL_DIM = 4           # [constant, vowel_flag, unused, unused]
ATTENTION_HEADS = 1
KEY_VALUE_HEADS = 1
HEAD_DIM = 4
INTERMEDIATE_SIZE = 2   # MLP is a no-op; minimum size
VOCAB_SIZE = 41         # 29 chars + PAD + QUERY + 10 syllable classes
ROPE_THETA = 200.0      # kept for architecture (not functionally used: Q=K=0)
RMS_NORM_EPS = 1e-6

MAX_WORD_LEN = 20       # maximum supported word length
SEQ_LEN = MAX_WORD_LEN + 2  # fixed: left-PAD(s) + letters + QUERY

# ── Turkish alphabet token mapping ──────────────────────────────────────────────

CHAR_TO_TOKEN = {
    'a': 1,  'b': 2,  'c': 3,  'ç': 4,  'd': 5,  'e': 6,  'f': 7,  'g': 8,
    'ğ': 9,  'h': 10, 'ı': 11, 'i': 12, 'j': 13, 'k': 14, 'l': 15,
    'm': 16, 'n': 17, 'o': 18, 'ö': 19, 'p': 20, 'r': 21, 's': 22,
    'ş': 23, 't': 24, 'u': 25, 'ü': 26, 'v': 27, 'y': 28, 'z': 29,
}

PAD_TOKEN = 0
QUERY_TOKEN = 30

# Syllable count output tokens: count c → token 30+c
MAX_SYLLABLE = 10
OUT_TOKENS = {c: 30 + c for c in range(1, MAX_SYLLABLE + 1)}

VOWELS = set("aeıioöuü")
VOWEL_TOKENS = {CHAR_TO_TOKEN[v] for v in VOWELS}
CONSONANT_TOKENS = {i for i in range(1, 30) if i not in VOWEL_TOKENS}

# ── Minimal Qwen3 architecture in PyTorch ───────────────────────────────────────


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=RMS_NORM_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps) * self.weight


def apply_rope(x, positions, theta):
    hd = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd))
    angles = positions.unsqueeze(-1).float() * inv_freq.unsqueeze(0)
    cos_a = torch.cos(angles).unsqueeze(0).unsqueeze(2)
    sin_a = torch.sin(angles).unsqueeze(0).unsqueeze(2)
    x_e, x_o = x[..., 0::2], x[..., 1::2]
    return torch.stack([x_e * cos_a - x_o * sin_a, x_e * sin_a + x_o * cos_a], dim=-1).flatten(-2)


class Qwen3Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(MODEL_DIM, HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(MODEL_DIM, HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(MODEL_DIM, HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(HEAD_DIM, MODEL_DIM, bias=False)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)

    def forward(self, x, positions):
        B, L, _ = x.shape
        q = apply_rope(self.q_norm(self.q_proj(x).view(B, L, 1, HEAD_DIM)), positions, ROPE_THETA)
        k = apply_rope(self.k_norm(self.k_proj(x).view(B, L, 1, HEAD_DIM)), positions, ROPE_THETA)
        v = self.v_proj(x).view(B, L, 1, HEAD_DIM)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        scores = scores + torch.triu(torch.full((L, L), float('-inf'), device=x.device), diagonal=1)
        attn_out = torch.matmul(F.softmax(scores, dim=-1), v)
        return self.o_proj(attn_out.transpose(1, 2).reshape(B, L, HEAD_DIM))


class Qwen3MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(MODEL_DIM, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(MODEL_DIM, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, MODEL_DIM, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layernorm = RMSNorm(MODEL_DIM)
        self.self_attn = Qwen3Attention()
        self.post_attention_layernorm = RMSNorm(MODEL_DIM)
        self.mlp = Qwen3MLP()

    def forward(self, x, positions):
        x = x + self.self_attn(self.input_layernorm(x), positions)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, MODEL_DIM)
        self.layers = nn.ModuleList([Qwen3Layer() for _ in range(MODEL_LAYERS)])
        self.norm = RMSNorm(MODEL_DIM)
        self.lm_head = nn.Linear(MODEL_DIM, VOCAB_SIZE, bias=False)

    def forward(self, input_ids):
        B, L = input_ids.shape
        positions = torch.arange(L, device=input_ids.device)
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, positions)
        return self.lm_head(self.norm(x))


# ── Hand-crafted weights ────────────────────────────────────────────────────────

def hand_set_weights(model):
    """Set all model weights to count vowels (= syllables) in Turkish words.

    The algorithm:
    1. Embeddings encode [constant, vowel_flag, 0, 0]
       Vowels get vowel_flag=+20, everything else gets 0.

    2. Q and K projections are ALL ZERO → QK-norm produces zero vectors →
       all attention scores are 0 → softmax yields uniform 1/L weights.
       This is the opposite of every other model in this repo, which uses
       sharp recency-biased attention via tuned RoPE.

    3. V reads vowel_flag: vowels contribute +v, others contribute 0.
       Uniform attention averages: output = #vowels × v / L.
       Since L is fixed (left-padding), this is proportional to #vowels.

    4. LM head classifies using a quadratic scheme:
       logit_c = 2c·V - c² = V² - (c-V)²
       This is maximized exactly at c = V = #vowels.
       Margin between correct and adjacent class = 1.0 in logit space.
    """
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        C = 100.0       # embedding constant (RMSNorm anchor)
        V_EMB = 20.0    # vowel flag embedding value

        # ── Embeddings (41 × 4) ──
        # Format: [constant, vowel_flag, 0, 0]
        emb = model.embed_tokens.weight

        emb[PAD_TOKEN] = torch.tensor([C, 0., 0., 0.])

        for ch in VOWELS:
            emb[CHAR_TO_TOKEN[ch]] = torch.tensor([C, V_EMB, 0., 0.])

        for tok in CONSONANT_TOKENS:
            emb[tok] = torch.tensor([C, 0., 0., 0.])

        for tok in [QUERY_TOKEN] + list(OUT_TOKENS.values()):
            emb[tok] = torch.tensor([C, 0., 0., 0.])

        # ── Layer 0: Uniform attention for counting ──
        #
        # Q_proj = 0, K_proj = 0 (already zero from p.zero_())
        # → QK-norm(0) = 0/√ε = 0  (zero in, zero out)
        # → RoPE(0) = 0             (rotation of zero is zero)
        # → scores = q·k = 0        (all pairs)
        # → softmax(0,...,0) = 1/L   (perfect uniform distribution)
        #
        # V reads vowel_flag (model dim 1) → head dim 0
        # Each vowel contributes V_EMB_NORMED / L to the average
        # Consonants and PAD contribute 0

        layer = model.layers[0]
        layer.input_layernorm.weight.fill_(1.0)

        # QK-norm weights: operate on zeros, value doesn't matter
        layer.self_attn.q_norm.weight.fill_(1.0)
        layer.self_attn.k_norm.weight.fill_(1.0)

        # V: read vowel_flag (model dim 1) → head dim 0
        layer.self_attn.v_proj.weight[0, 1] = 1.0

        # O: route head dim 0 → model dim 1
        layer.self_attn.o_proj.weight[1, 0] = 1.0

        # MLP: no-op (gate=0 → silu(0)=0 → output=0)
        layer.post_attention_layernorm.weight.fill_(1.0)

        # ── Final norm + LM head ──
        model.norm.weight.fill_(1.0)

        # After input_layernorm, a vowel's dim 1:
        #   vowel_normed = V_EMB / √((C² + V_EMB²) / MODEL_DIM)
        vowel_rms = math.sqrt((C ** 2 + V_EMB ** 2) / MODEL_DIM)
        vowel_normed = V_EMB / vowel_rms

        # After uniform attention + O_proj + residual, QUERY dim 1:
        #   hidden_dim1 = #vowels × vowel_normed / SEQ_LEN
        #
        # After final RMSNorm (rms ≈ C / √MODEL_DIM):
        #   normed_dim0 ≈ C / (C/√D) = √D = β
        #   normed_dim1 ≈ hidden_dim1 / (C/√D) = #vowels × γ
        final_rms_approx = C / math.sqrt(MODEL_DIM)
        beta = C / final_rms_approx     # = √MODEL_DIM = 2.0
        gamma = vowel_normed / (SEQ_LEN * final_rms_approx)

        # LM head: logit_c = lm[c,0]×β + lm[c,1]×γ×V
        # Want: logit_c = 2cV - c²  →  argmax = V = #vowels
        #   lm[c,1]×γ = 2c  →  lm[c,1] = 2c / γ
        #   lm[c,0]×β = -c² →  lm[c,0] = -c² / β
        lm = model.lm_head.weight
        for c in range(1, MAX_SYLLABLE + 1):
            lm[OUT_TOKENS[c]] = torch.tensor([
                -(c ** 2) / beta,
                2 * c / gamma,
                0.,
                0.,
            ])


# ── Encoding and prediction ─────────────────────────────────────────────────────

def encode_word(word):
    """Encode a Turkish word with left-padding to fixed length SEQ_LEN.

    Format: [PAD, PAD, ..., char1, char2, ..., charN, QUERY]
    Total length is always SEQ_LEN = MAX_WORD_LEN + 2.
    """
    chars = [CHAR_TO_TOKEN[ch] for ch in word.lower()]
    if len(chars) > MAX_WORD_LEN:
        raise ValueError(f"Word too long ({len(chars)} > {MAX_WORD_LEN}): {word!r}")
    n_pad = SEQ_LEN - len(chars) - 1  # fill left with PAD, 1 slot for QUERY
    return [PAD_TOKEN] * n_pad + chars + [QUERY_TOKEN]


def count_vowels(word):
    """Ground truth: count vowels in a Turkish word."""
    return sum(1 for ch in word.lower() if ch in VOWELS)


def syllabify(word):
    """Split a Turkish word into syllables using standard heceleme rules.

    Rules (from TDK):
      - Between two vowels, the last consonant goes with the next vowel,
        the rest stay with the previous vowel.
      - Adjacent vowels each form their own syllable.

    Examples:
      syllabify("araba")    → ["a", "ra", "ba"]
      syllabify("endüstri") → ["en", "düst", "ri"]
      syllabify("saat")     → ["sa", "at"]
    """
    chars = list(word.lower())
    n = len(chars)
    if n == 0:
        return []

    vowel_pos = [i for i, ch in enumerate(chars) if ch in VOWELS]

    if len(vowel_pos) <= 1:
        return [''.join(chars)]

    # Find split points between each pair of adjacent vowels
    splits = []
    for k in range(len(vowel_pos) - 1):
        v1 = vowel_pos[k]
        v2 = vowel_pos[k + 1]
        consonants_between = v2 - v1 - 1

        if consonants_between == 0:
            # Adjacent vowels: split between them (sa|at)
            splits.append(v2)
        else:
            # Last consonant goes with next vowel (bar|dak, en|düst|ri)
            splits.append(v2 - 1)

    syllables = []
    prev = 0
    for s in splits:
        syllables.append(''.join(chars[prev:s]))
        prev = s
    syllables.append(''.join(chars[prev:]))
    return syllables


def predict_batch(model, words):
    """Run model, return predicted syllable counts."""
    encoded = [encode_word(w) for w in words]
    x = torch.tensor(encoded, dtype=torch.long)
    with torch.no_grad():
        logits = model(x)

    out_ids = [OUT_TOKENS[c] for c in range(1, MAX_SYLLABLE + 1)]
    results = []
    for i in range(len(words)):
        query_logits = logits[i, -1, out_ids]  # QUERY is always last position
        results.append(query_logits.argmax().item() + 1)  # 0-indexed → count
    return results


# ── Test suite ──────────────────────────────────────────────────────────────────

TEST_WORDS = [
    # ═══════════════════════════════════════════════════════════════════
    # 1 hece (1 vowel)
    # ═══════════════════════════════════════════════════════════════════
    ("göz", 1),             # eye
    ("süt", 1),             # milk
    ("et", 1),              # meat
    ("at", 1),              # horse
    ("ev", 1),              # house
    ("el", 1),              # hand
    ("bir", 1),             # one
    ("top", 1),             # ball
    ("son", 1),             # end
    ("yol", 1),             # road
    ("kuş", 1),             # bird
    ("o", 1),               # that (single letter)
    ("iç", 1),              # inside

    # ═══════════════════════════════════════════════════════════════════
    # 2 hece (2 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("kitap", 2),           # book
    ("kalem", 2),           # pen
    ("masa", 2),            # table
    ("kapı", 2),            # door
    ("deniz", 2),           # sea
    ("gece", 2),            # night
    ("pilot", 2),           # pilot
    ("şoför", 2),           # driver
    ("elma", 2),            # apple
    ("alkol", 2),           # alcohol
    ("dolap", 2),           # cabinet

    # ═══════════════════════════════════════════════════════════════════
    # 3 hece (3 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("araba", 3),           # car
    ("otobüs", 3),          # bus
    ("patates", 3),         # potato
    ("kiralık", 3),         # for rent
    ("üzüntü", 3),          # sorrow
    ("bilgili", 3),         # knowledgeable

    # ═══════════════════════════════════════════════════════════════════
    # 4 hece (4 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("televizyon", 4),      # television
    ("bilgisayar", 4),      # computer
    ("cumhuriyet", 4),      # republic
    ("hesaplama", 4),       # calculation

    # ═══════════════════════════════════════════════════════════════════
    # 5 hece (5 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("üniversite", 5),      # university
    ("imparatorluk", 5),    # empire
    ("ansiklopedi", 5),     # encyclopedia

    # ═══════════════════════════════════════════════════════════════════
    # 6 hece (6 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("kararsızlıkları", 6), # their indecisions

    # ═══════════════════════════════════════════════════════════════════
    # 7 hece (7 vowels)
    # ═══════════════════════════════════════════════════════════════════
    ("güzelleştiriciler", 7),  # beautifiers
]

# Syllabification test cases (from TDK heceleme kuralları)
SYLLABLE_TESTS = [
    # Rule 2: single consonant → goes with next vowel
    ("misal", ["mi", "sal"]),
    ("kabile", ["ka", "bi", "le"]),
    ("sinema", ["si", "ne", "ma"]),
    ("mücadele", ["mü", "ca", "de", "le"]),
    # Rule 3: two consonants → split between them
    ("bardak", ["bar", "dak"]),
    ("hoşnut", ["hoş", "nut"]),
    ("istasyon", ["is", "tas", "yon"]),
    ("toptancı", ["top", "tan", "cı"]),
    # Rule 4: three consonants → first two stay, last goes
    ("endüstri", ["en", "düst", "ri"]),
    ("apartman", ["a", "part", "man"]),
    ("sürpriz", ["sürp", "riz"]),
    ("denklik", ["denk", "lik"]),
    ("bandrol", ["band", "rol"]),
    # Rule 5: adjacent vowels → separate syllables
    ("saat", ["sa", "at"]),
    ("şair", ["şa", "ir"]),
    ("daima", ["da", "i", "ma"]),
    ("realite", ["re", "a", "li", "te"]),
    # Rule 6: compound words → syllabify as one word
    ("ilkokul", ["il", "ko", "kul"]),
    ("denizaltı", ["de", "ni", "zal", "tı"]),
]


# ── Self-test ───────────────────────────────────────────────────────────────────

def run_self_test(model):
    """Run all test cases. Print failures and raise on any mismatch."""
    # ── Transformer syllable counting ──
    words = [w for w, _ in TEST_WORDS]
    expected = [e for _, e in TEST_WORDS]
    predictions = predict_batch(model, words)

    passed = 0
    failed = 0
    for (word, exp), pred in zip(TEST_WORDS, predictions):
        if pred == exp:
            passed += 1
        else:
            failed += 1
            actual = count_vowels(word)
            print(f"  FAIL: {word:20s} expected={exp}, got={pred}, vowels={actual}")

    total = passed + failed
    if failed > 0:
        raise AssertionError(
            f"{failed}/{total} test cases failed "
            f"({passed}/{total} passed, {100*passed/total:.1f}% accuracy)"
        )
    print(f"self-test passed ({total} words, 100% accuracy)")

    # ── Syllabification ──
    syl_passed = 0
    syl_failed = 0
    for word, expected_syls in SYLLABLE_TESTS:
        result = syllabify(word)
        if result == expected_syls:
            syl_passed += 1
        else:
            syl_failed += 1
            print(f"  FAIL: syllabify({word!r}) = {result}, expected {expected_syls}")

    syl_total = syl_passed + syl_failed
    if syl_failed > 0:
        raise AssertionError(
            f"{syl_failed}/{syl_total} syllabification tests failed"
        )
    print(f"syllabification test passed ({syl_total} words, 100% accuracy)")


# ── Utilities ───────────────────────────────────────────────────────────────────

def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def build_model():
    model = Qwen3Model()
    hand_set_weights(model)
    model.eval()
    return model


# ── Demo ────────────────────────────────────────────────────────────────────────

def demo(model, words):
    """Count syllables and show results with syllabification."""
    predictions = predict_batch(model, words)
    for word, count in zip(words, predictions):
        syls = syllabify(word)
        print(f"  {word:20s} → {count} hece  ({'-'.join(syls)})")


# ── CLI ─────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Turkish Syllable Counter — Hand-Crafted Transformer (436 params)"
    )
    parser.add_argument("words", nargs="*", help="Turkish words to count syllables")
    parser.add_argument("--self-test", action="store_true", default=False,
                        help="Run the built-in test suite")
    return parser.parse_args()


def main():
    model = build_model()
    print(f"parameter count: {count_parameters(model)}")

    args = parse_args()

    if args.words and not args.self_test:
        demo(model, args.words)
    else:
        run_self_test(model)
        if args.words:
            print()
            demo(model, args.words)


if __name__ == "__main__":
    main()
