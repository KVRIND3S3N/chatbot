import pandas as pd

# --- 1. ADIM: VERİYİ YÜKLEME VE İLK KONTROLLER ---
dosya_yolu = 'turkish_polite_chat.csv'
df = None # df'i başlangıçta None olarak ayarlayalım

try:
    df = pd.read_csv(dosya_yolu)
    print("Veri başarıyla yüklendi!")
    print("İlk 5 satır:")
    print(df.head())

    print("\nVeri hakkında genel bilgiler:")
    df.info()

    print("\nEksik veri kontrolü (her sütun için):")
    print(df.isnull().sum())

except FileNotFoundError:
    print(f"HATA: '{dosya_yolu}' bulunamadı. Lütfen dosya adını ve yolunu kontrol edin.")
except Exception as e:
    print(f"HATA: Veri yüklenirken bir sorun oluştu: {e}")


# --- 2. ADIM: VERİYİ FORMATLAMA (Eğer veri başarıyla yüklendiyse) ---
def format_dialogues_for_nanogpt(dataframe):
    formatted_texts = []
    for index, row in dataframe.iterrows():
        user_text = str(row['user'])
        chat_text = str(row['chat'])

        if not user_text or not chat_text or pd.isna(user_text) or pd.isna(chat_text):
            print(f"Uyarı: {index}. satırda eksik veri bulundu, atlanıyor.")
            continue

        formatted_string = f"<|user|> {user_text} <|chatbot|> {chat_text} <|endoftext|>"
        formatted_texts.append(formatted_string)
    return formatted_texts

if df is not None: # df None değilse (yani veri başarıyla yüklendiyse) devam et
    print("\nFormatlama işlemi başlıyor...")
    formatlanmis_veriler = format_dialogues_for_nanogpt(df)

    if formatlanmis_veriler: # Eğer formatlanmış veri listesi boş değilse
        print("\nİlk formatlanmış diyalog örneği:")
        print(formatlanmis_veriler[0]) # Listenin ilk elemanını yazdır
        print(f"\nToplam {len(formatlanmis_veriler)} adet diyalog formatlandı.")
    else:
        print("Formatlanacak uygun veri bulunamadı veya tüm satırlar atlandı.")
else:
    print("\nVeri yüklenemediği için formatlama işlemi yapılamıyor.")

    # ... (önceki kodlarınız: import pandas, veri yükleme, format_dialogues_for_nanogpt fonksiyonu ve çağrılması) ...

# --- 3. ADIM: TOKENİZASYON (Eğer formatlanmış veri varsa) ---
if 'formatlanmis_veriler' in locals() and formatlanmis_veriler:
    import tiktoken # tiktoken'ı burada import edelim ki sadece gerektiğinde yüklensin

    print("\nTokenizasyon işlemi başlıyor...")
    try:
        # nanoGPT için yaygın olarak kullanılan "gpt2" kodlayıcısını alıyoruz.
        # Diğer seçenekler "cl100k_base" (ChatGPT modelleri için) veya "p50k_base" olabilir.
        # nanoGPT örnekleri genellikle "gpt2" ile başlar.
        enc = tiktoken.get_encoding("gpt2")

        all_tokens = []
        # formatlanmis_veriler listesindeki her bir diyalog metnini tokenize et
        for text_dialogue in formatlanmis_veriler:
            tokens = enc.encode_ordinary(text_dialogue) # _ordinary özel token'ları görmezden gelir,
                                                        # eğer özel token'ları da vocab'a ekleyecekseniz .encode() kullanabilirsiniz.
                                                        # Şimdilik _ordinary ile başlayalım, özel token'ları metin olarak işler.
            all_tokens.extend(tokens) 

        print(f"\nBaşarıyla tokenize edildi!")
        print(f"İlk 100 token ID'si: {all_tokens[:100]}")
        print(f"Toplam token sayısı: {len(all_tokens)}")

# İsteğe bağlı: İlk diyaloğun token'larını ve decode edilmiş halini görelim (doğrulama için)
        if formatlanmis_veriler:
                # İlk diyaloğu encode_ordinary edip decode ederek doğruluğunu kontrol edelim
                # Bu, all_tokens listesinin nasıl oluşturulduğuyla tutarlı olacaktır.
                first_dialogue_tokens_check = enc.encode_ordinary(formatlanmis_veriler[0]) # DİKKAT: .encode_ordinary() olarak değiştirildi
                decoded_first_dialogue_check = enc.decode(first_dialogue_tokens_check) # decode işlemi aynı kalabilir
                
                print(f"\n--- Doğrulama İçin İlk Diyalog ---")
                print(f"Orijinal Metin: {formatlanmis_veriler[0]}")
                print(f"Token ID'leri ('encode_ordinary' ile) (ilk 50): {first_dialogue_tokens_check[:50]}...")
                print(f"Decode Edilmiş Metin: {decoded_first_dialogue_check}")

    except ModuleNotFoundError:
        print("HATA: tiktoken kütüphanesi bulunamadı.")
        print("Lütfen terminalde 'pip install tiktoken' komutuyla kurun.")
    except Exception as e:
        print(f"HATA: Tokenizasyon sırasında bir sorun oluştu: {e}")
else:
    print("\nFormatlanmış veri bulunamadığı için tokenizasyon işlemi yapılamıyor.")

# ... (önceki kodlarınız: import pandas, veri yükleme, formatlama, tokenizasyon) ...
# all_tokens listesinin dolu olduğunu varsayıyoruz.

# --- 4. ADIM: TOKEN'LARI KAYDETMEK VE EĞİTİM/DOĞRULAMA SETLERİNE AYIRMAK ---
if 'all_tokens' in locals() and all_tokens:
    import numpy as np # numpy'ı burada import edelim

    print(f"\nToplam {len(all_tokens)} adet token işlenecek.")

    # Token'ları numpy array'ine çevirme. 
    # GPT-2 tokenizer'ı yaklaşık 50257 token içerir, bu yüzden uint16 (0-65535) yeterlidir.
    try:
        all_tokens_np = np.array(all_tokens, dtype=np.uint16)
    except ValueError as ve:
        print(f"HATA: Token'lar numpy dizisine dönüştürülürken bir sorun oluştu: {ve}")
        print("Token ID'leriniz arasında 65535'ten büyük bir değer olabilir. Bu durumda dtype=np.int32 gibi daha büyük bir tip deneyin.")
        all_tokens_np = None # Hata durumunda None olarak ayarlayalım

    if all_tokens_np is not None:
        # Tüm token'ları tek bir dosyaya kaydetme (opsiyonel ama iyi bir pratik)
        try:
            with open('turkish_dialogues_tokens.bin', 'wb') as f:
                all_tokens_np.tofile(f)
            print("Tüm token'lar 'turkish_dialogues_tokens.bin' dosyasına başarıyla kaydedildi.")
        except Exception as e:
            print(f"HATA: Tüm token'lar kaydedilirken bir sorun oluştu: {e}")

        # Veriyi eğitim ve doğrulama setlerine ayırma (genellikle %90 eğitim, %10 doğrulama)
        n = len(all_tokens_np)
        train_cutoff = int(n * 0.9)

        train_data_np = all_tokens_np[:train_cutoff]
        val_data_np = all_tokens_np[train_cutoff:]

        print(f"Eğitim seti token sayısı: {len(train_data_np)}")
        print(f"Doğrulama seti token sayısı: {len(val_data_np)}")

        # Eğitim ve doğrulama setlerini ayrı dosyalara kaydetme
        # nanoGPT genellikle train.bin ve val.bin dosyalarını bu formatta bekler
        try:
            with open('train.bin', 'wb') as f:
                train_data_np.tofile(f)
            print("Eğitim token'ları 'train.bin' dosyasına başarıyla kaydedildi.")

            with open('val.bin', 'wb') as f:
                val_data_np.tofile(f)
            print("Doğrulama token'ları 'val.bin' dosyasına başarıyla kaydedildi.")
            print("\nVeri hazırlama ve kaydetme işlemleri tamamlandı!")
        except Exception as e:
            print(f"HATA: Eğitim/doğrulama token'ları kaydedilirken bir sorun oluştu: {e}")
else:
    print("\nTokenize edilmiş veri ('all_tokens') bulunamadığı için kaydetme ve bölme işlemi yapılamıyor.")