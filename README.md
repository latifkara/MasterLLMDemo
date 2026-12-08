---
title: MasterLLMDemo
emoji: 💬
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 5.42.0
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_scopes:
- inference-api
short_description: chat bot app for LLM basics
---

# MasterLLMDemo

PyTorch ile **sıfırdan yazılmış** küçük bir decoder-only Transformer dil modeli ve onunla sohbet etmeyi sağlayan bir Gradio arayüzü.

Amaç büyük bir model üretmek değil, bir LLM'in parçalarını (tokenizer, attention, pozisyon kodlaması, eğitim döngüsü, metin üretimi) tek tek yazıp nasıl çalıştığını görmek. Proje KTÜ yüksek lisans "Learn LLM" çalışmasının bir parçasıdır.

- **Canlı demo:** [Hugging Face Space](https://huggingface.co/spaces/Abdallatif/MasterLLMDemo)
- **Kaynak kod:** [GitHub](https://github.com/latifkara/MasterLLMDemo)

---

## İçindekiler

- [Hızlı başlangıç](#hızlı-başlangıç)
- [Örnek kullanım](#örnek-kullanım)
- [Modeli eğitmek](#modeli-eğitmek)
- [Mimari](#mimari)
- [Proje yapısı](#proje-yapısı)
- [Checkpoint formatı](#checkpoint-formatı)
- [Bilinen sınırlamalar](#bilinen-sınırlamalar)

---

## Hızlı başlangıç

Python 3.10+ gerekir.

```bash
git clone https://github.com/latifkara/MasterLLMDemo.git
cd MasterLLMDemo
pip install -r requirements.txt
python app.py
```

Uygulama açılınca terminalde yerel adres (`http://127.0.0.1:7860`) ve `share=True` sayesinde geçici bir herkese açık bağlantı görünür.

> Model dosyaları Git LFS ile saklanır. `.pth` dosyaları birkaç yüz baytlık metin olarak indiyse `git lfs install && git lfs pull` çalıştırın.

## Örnek kullanım

Model soru-cevap için değil, **cümle tamamlamak** için eğitildi ve yalnızca 64 token'lık İngilizce bir sözlük biliyor. Bu yüzden cümlenin başını yazın:

| Girdi | Modelin cevabı |
|---|---|
| `the capital of france is` | paris. |
| `the capital of germany is` | berlin. |
| `the capital of italy is` | rome. |
| `paris is known for` | art and fashion. |
| `Berlin is` | in germany. |
| `rome is in` | spain. ❌ |

Son örnekteki hata modelin küçüklüğünden kaynaklanır. Sözlükte olmayan kelimeler (Türkçe kelimeler, "hello" vb.) `<unk>` token'ına dönüşür ve cevap anlamsızlaşır.

Arayüzden ayrıca:
- **Model Version** ile `v1` ve `v2` modelleri arasında geçiş yapabilir,
- **Max New Tokens** ile üretilecek en fazla token sayısını ayarlayabilir (model `.` üretince durur),
- **Load Custom Model** bölümünden URL veya dosya ile başka bir checkpoint yükleyebilirsiniz.

## Modeli eğitmek

```bash
python train.py                 # v1 modelini eğitir
python train.py --version v2    # v2 modelini eğitir
```

Varsayılan ayarlarla model ~38 bin parametredir ve 200 epoch'ta loss ≈ 0.10'a iner. Bu boyutta GPU gerekmez:

| Sürüm | Eğitim şekli | CPU'da süre |
|---|---|---|
| v1 | Pencereler tek tek (109 adım/epoch) | ~8 dakika |
| v2 | Mini-batch, 16'lık (7 adım/epoch) | ~1 dakika |
 GPU varsa betik onu otomatik kullanır, yani Google Colab'da da değişiklik yapmadan çalışır.

| Parametre | Varsayılan | Açıklama |
|---|---|---|
| `--version` | `v1` | Hangi model kodunun (`v1/` veya `v2/`) eğitileceği |
| `--data` | `data/text.txt` | Eğitim metni |
| `--tokenizer` | `<version>/tokenizer.json` | Sözlük dosyası |
| `--out` | `<version>/master_model_trained.pth` | Kaydedilecek checkpoint |
| `--epochs` | `200` | Epoch sayısı |
| `--lr` | `3e-3` | Öğrenme oranı (AdamW + cosine schedule) |
| `--context-length` | `32` | Bağlam penceresi (token) |
| `--stride` | `4` | Eğitim pencereleri arasındaki kayma |
| `--embedding-dim` | `32` | Gömme boyutu |
| `--num-heads` | `2` | Attention başlığı sayısı |
| `--num-layers` | `3` | Decoder blok sayısı |
| `--batch-size` | `16` | Mini-batch boyutu (yalnızca v2) |
| `--device` | `cuda` varsa `cuda`, yoksa `cpu` | Eğitim cihazı |

Örnek: `python train.py --version v2 --batch-size 32 --embedding-dim 64`

**Kendi verinizle eğitmek için** `data/text.txt` dosyasını değiştirin. Tokenizer sabit bir sözlük kullandığı için metindeki kelimeler `<version>/tokenizer.json` içinde yoksa `<unk>` olur. Betik başlangıçta kaç bilinmeyen token olduğunu yazdırır. Yeni kelimeler eklerseniz sözlüğü de genişletin (`<pad>` id'si `TextDataset.py` içinde `63` olarak sabittir).

## Mimari

```
metin ──► MasterTokenizer ──► token id'leri
                                  │
                         nn.Embedding (vocab → d)
                                  │
                      Rotary pozisyon kodlaması (RoPE)
                                  │
              ┌──────── MasterDecoderBlock × N ────────┐
              │  Multi-head causal self-attention      │
              │  + LayerNorm + residual                │
              │  Gated MLP (GELU)                      │
              │  + LayerNorm + residual                │
              └────────────────────────────────────────┘
                                  │
                        lm_head (d → vocab)
                                  │
                   greedy decoding ile sonraki token
```

| Bileşen | Dosya | Not |
|---|---|---|
| Tokenizer | `MasterTokenizer.py` | Boşluğa göre böler, her kelimeyi sözlükteki **en uzun eşleşen alt kelimelerle** parçalar (`states` → `state` + `s`). |
| Pozisyon kodlaması | `MasterModel.py` | RoPE; gömme vektörünün iki yarısını konuma bağlı açıyla döndürür. |
| Attention | `CausalSelfAttention.py`, `MasterMultiHeadAttentionOld.py` | Her başlık ayrı Q/K/V katmanlarına sahip; alt üçgen maske ile ileriye bakış engellenir; başlıklar birleştirilip projekte edilir. |
| Layer norm | `MasterLayerNormalization.py` | Öğrenilebilir ölçek, bias yok. |
| MLP | `MasterMLP.py`, `GELU.py` | Kapılı (gated) yapı; GELU'nun tanh yaklaşımı elle yazıldı. |
| Veri seti | `TextDataset.py` | Token dizisini kayan pencerelere böler; hedef, girdinin bir token kaydırılmış hâlidir. |

Şema v1'in akışını gösterir. v2'deki farklar bir sonraki bölümde.

## v1 ve v2 farkları

| | v1 | v2 |
|---|---|---|
| Girdi şekli | Yalnızca `(T,)` → `(T, vocab)` | `(T,)` **veya batch** `(B, T)` → `(B, T, vocab)` |
| Attention | `q @ k.T`, başlıklar `dim=1` ile birleşir (yalnızca 2B) | `q @ k.transpose(-2, -1)`, başlıklar `dim=-1` ile birleşir |
| RoPE | `input.shape` = `(T, D)` varsayar | Son iki boyutu kullanır, batch boyutu üzerinden yayılır |
| Decoder bloğu | Residual yolu normalize edilir, `norm_1`/`norm_2` iki alt katmanda tekrar kullanılır | **Pre-norm** (GPT-2/LLaMA gibi): `x = x + attn(norm_1(x))`, `x = x + mlp(norm_2(x))` |
| Dropout | Attention'da 0.5 | Attention ve residual'da 0.1 |
| Çıkış | `lm_head` | `final_norm` + `lm_head` |
| Eğitim | Pencereler tek tek | `DataLoader` ile mini-batch |
| Üretim | `generate` (tek cümle) | `generate` + **`generate_batch`** (birden çok cümle aynı anda) |

`generate_batch` cümleleri sağdan doldurur ve her cümlenin sonraki token'ını kendi son gerçek pozisyonundan okur. Causal maske gerçek token'ların sağdaki dolguyu görmesini engellediği için sonuç, her cümleye ayrı ayrı `generate` çağırmakla birebir aynıdır:

```python
from v2.MasterModel import MasterModel
from v2.MasterTokenizer import MasterTokenizer
import torch

ckpt = torch.load("v2/master_model_trained.pth")
model = MasterModel(**ckpt["config"], device="cpu")
model.load_state_dict(ckpt["state_dict"]); model.eval()
tok = MasterTokenizer("v2/tokenizer.json")

prompts = ["the capital of france is", "paris is known for", "the capital of spain is"]
for ids in model.generate_batch([tok.encode(p) for p in prompts], max_new_tokens=20):
    print(tok.decode(ids))
# the capital of france is paris.
# paris is known for art and fashion.
# the capital of spain is madrid.
```

## Proje yapısı

```
MasterLLMDemo/
├── app.py              # Gradio sohbet arayüzü
├── train.py            # Eğitim betiği
├── requirements.txt
├── data/
│   └── text.txt        # Eğitim metni (Avrupa başkentleri)
├── v1/                 # Model kodunun ilk sürümü (varsayılan)
│   ├── MasterModel.py
│   ├── MasterDecoderBlock.py
│   ├── MasterMultiHeadAttentionOld.py
│   ├── CausalSelfAttention.py
│   ├── MasterLayerNormalization.py
│   ├── MasterMLP.py
│   ├── GELU.py
│   ├── MasterTokenizer.py
│   ├── TextDataset.py
│   ├── tokenizer.json            # 64 token'lık sözlük
│   ├── master_model_trained.pth  # train.py ile eğitilen model (varsayılan)
│   └── master_model*.pt[h]       # Eski deneme checkpoint'leri
└── v2/                 # Batch destekli, pre-norm ikinci sürüm (aynı dosya adları)
    ├── ...                       # yalnızca v2'den import eder
    ├── tokenizer.json
    └── master_model_trained.pth  # train.py --version v2 ile eğitilen model
```

`v1/` kursun orijinal kodunu (hata düzeltmeleriyle) korur; `v2/` onun batch destekli ve modern decoder bloklu hâlidir. İkisi de arayüzden seçilip karşılaştırılabilir.

## Checkpoint formatı

`train.py` modeli sürümü ve ayarlarıyla birlikte kaydeder, böylece uygulama doğru kodu ve mimariyi kendisi seçer:

```python
{
    "version": "v2",
    "config": {"vocab_size": 64, "embedding_dim": 32, "num_heads": 2,
               "num_layers": 3, "context_length": 32},
    "state_dict": {...},
}
```

Yalnızca `state_dict` içeren eski checkpoint'ler (`master_model.pt`, `master_model_v2.pt`, `master_model_v3.pth`) de yüklenebilir; bunlar her zaman v1 koduyla ve `embedding_dim=4, num_heads=2, num_layers=3, context_length=32` varsayılır.

## Bilinen sınırlamalar

- **Çok küçük model ve veri:** ~465 token'lık metinle eğitildi; ezberlediği cümlelerin dışında genelleme yapamaz.
- **v1'de batch desteği yok:** v1'in attention'ı 2 boyutlu (`q @ k.T`) olduğu için her seferinde tek dizi işler. Batch için v2'yi kullanın.
- **Sabit sözlük:** Tokenizer yeni kelime öğrenmez; sözlük dışındaki her şey `<unk>` olur.
- **Greedy decoding:** Her adımda en olası token seçilir; sampling/temperature yoktur.
- **Bağlam penceresi 32 token:** Daha uzun girdilerin yalnızca son kısmı dikkate alınır.

Bu sınırlamalar bilinçli olarak basit tutulmuş bir öğrenme projesinin parçasıdır ve sonraki sürümlerde denenebilecek iyileştirme adaylarıdır.
