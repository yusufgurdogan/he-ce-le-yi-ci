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

## Test Kapsamı

39 Türkçe kelime, 1–7 hece aralığında test edilir. Tüm testlerde %100 doğruluk hedeflenir.

## Lisans

Bu proje [LICENSE](LICENSE) dosyasındaki koşullar altında lisanslanmıştır.
