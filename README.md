# Turkish Syllable Counter — Hand-Crafted Transformer

Elle tasarlanmış ağırlıklara sahip, sadece **436 parametre** ile Türkçe kelimelerdeki heceleri sayan minimal bir Qwen3 transformer modeli.

## Nasıl Çalışır?

Türkçede hece sayısı = ünlü harflerin sayısı. Model bu kuralı transformer mimarisinde şöyle uygular:

1. **Embedding**: Her token `[sabit, ünlü_flag, 0, 0]` olarak kodlanır. Ünlüler `+20`, diğerleri `0` alır.
2. **Uniform Attention**: Q ve K projeksiyon ağırlıkları sıfırdır → softmax her pozisyona eşit `1/L` ağırlık verir.
3. **Value Projection**: Ünlü flag'ini okur → attention çıktısı = `#ünlü / L`.
4. **LM Head**: Kuadratik logit şeması (`logit_c = 2c·V - c²`) ile doğru hece sayısını seçer.

## Mimari

| Özellik | Değer |
|---|---|
| Katman sayısı | 1 |
| Hidden size | 4 |
| Attention head | 1 |
| Toplam parametre | 436 |
| Kelime hazinesi | 41 token (29 Türkçe harf + PAD + QUERY + 10 hece sınıfı) |
| Hece aralığı | 1–10 |
| Maks. kelime uzunluğu | 20 karakter |

## Kurulum

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Kullanım

### Hece sayma

```bash
python turkish_syllable.py merhaba dünya üniversite
```

### Self-test

```bash
python turkish_syllable.py --self-test
```

### İkisi birlikte

```bash
python turkish_syllable.py --self-test merhaba dünya
```

## Heceleme

Hece saymanın yanı sıra, TDK kurallarına göre kelimeleri hecelerine ayırır:

```
endüstri  → 3 hece  (en-düst-ri)
apartman  → 3 hece  (a-part-man)
saat      → 2 hece  (sa-at)
üniversite→ 5 hece  (ü-ni-ver-si-te)
```

Temel ilke: iki ünlü arasındaki ünsüz grubunun **son ünsüzü** her zaman sonraki ünlüye gider, geri kalanlar önceki ünlüde kalır.

## Test Kapsamı

- 39 Türkçe kelime ile transformer hece sayımı testi
- 19 Türkçe kelime ile heceleme testi (TDK kuralları)
- Tüm testlerde %100 doğruluk

## Esin Kaynağı

[N8python'un 343 parametrelik toplama modeli](https://gist.github.com/N8python/02e41d156ec615328cde2e1e5c0e9d53) — iki 10 basamaklı sayıyı kusursuz toplayan el yapımı Qwen3 transformer.

## Lisans

Bu proje [LICENSE](LICENSE) dosyasındaki koşullar altında lisanslanmıştır.
