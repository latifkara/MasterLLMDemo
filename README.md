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

Varsayılan ayarlarla model ~38 bin parametredir ve **CPU'da yaklaşık 8 dakikada** eğitilir (200 epoch, loss ≈ 2.26 → 0.10). Bu boyutta GPU gerekmez. GPU varsa betik onu otomatik kullanır, yani Google Colab'da da değişiklik yapmadan çalışır.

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
| `--device` | `cuda` varsa `cuda`, yoksa `cpu` | Eğitim cihazı |

Örnek: `python train.py --epochs 300 --embedding-dim 64`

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
└── v2/                 # Bağımsız ikinci sürüm (aynı dosya yapısı)
    ├── ...                       # v1 ile aynı modüller, yalnızca v2'den import eder
    ├── tokenizer.json
    └── master_model_trained.pth  # train.py --version v2 ile eğitilen model
```

`v2/` kendi başına çalışan bir kopyadır: modüllerini yalnızca `v2`'den içe aktarır ve kendi eğitilmiş modeline sahiptir. Şu an kodu `v1` ile aynıdır; böylece `v1`'i bozmadan yeni denemeler (ör. batch desteği, daha büyük model) `v2` üzerinde yapılabilir ve arayüzden iki sürüm karşılaştırılabilir.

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

Yalnızca `state_dict` içeren eski checkpoint'ler (`master_model.pt`, `master_model_v2.pt`, `master_model_v3.pth`) de yüklenebilir; bunlar için arayüzde seçili sürüm ve `embedding_dim=4, num_heads=2, num_layers=3, context_length=32` varsayılır.

## Bilinen sınırlamalar

- **Çok küçük model ve veri:** ~465 token'lık metinle eğitildi; ezberlediği cümlelerin dışında genelleme yapamaz.
- **Batch desteği yok:** Attention 2 boyutlu tensörlerle (`q @ k.T`) yazıldığı için model her seferinde tek bir dizi işler; eğitim döngüsü pencereleri tek tek dolaşır.
- **Sabit sözlük:** Tokenizer yeni kelime öğrenmez; sözlük dışındaki her şey `<unk>` olur.
- **Greedy decoding:** Her adımda en olası token seçilir; sampling/temperature yoktur.
- **Bağlam penceresi 32 token:** Daha uzun girdilerin yalnızca son kısmı dikkate alınır.

Bu sınırlamalar bilinçli olarak basit tutulmuş bir öğrenme projesinin parçasıdır ve `v2/` üzerinde denenebilecek iyileştirme adaylarıdır.
