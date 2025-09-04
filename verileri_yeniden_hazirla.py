import pandas as pd
import numpy as np
import tiktoken
import os

# --- ADIM 1: EKLENECEK YENİ SORU-CEVAP METİNLERİNİ TANIMLA ---
# (Daha önce konuştuğumuz, Bingöl Üniversitesi, sizin tanıtımınız ve Doç. Dr. Nuh Alpaslan için olanlar
# ve en son eklediğimiz kapsamlı Bingöl Üniversitesi Soru-Cevabı)
yeni_qa_metinleri = [
    "<|user|> Bingöl Üniversitesi ne zaman kuruldu? <|chatbot|> Bingöl Üniversitesi, 29 Mayıs 2007 tarihinde Bingöl'de kurulmuş bir devlet üniversitesidir. <|endoftext|>",
    "<|user|> Bingöl Üniversitesi'nin öğrenci sayısı hakkında bilgi verir misin? <|chatbot|> Bingöl Üniversitesi, yaklaşık 15.000'den fazla öğrenciye ev sahipliği yapmaktadır. <|endoftext|>",
    "<|user|> Bingöl Üniversitesi hangi alanlarda pilot üniversite seçilmiştir? <|chatbot|> Üniversite, Tarım ve Havza Bazlı Kalkınma alanında ve Yükseköğretimde 'Dijital Dönüşüm' çalışmalarında pilot üniversite olarak seçilmiştir. <|endoftext|>",
    "<|user|> Bu chatbot'u kim tasarladı ve geliştirdi? <|chatbot|> Bu chatbot Furkan ERDEM tarafından geliştirilmiştir. Furkan ERDEM, Bilgisayar Mühendisliği 3. sınıf öğrencisidir. <|endoftext|>",
    "<|user|> Furkan ERDEM kimdir? <|chatbot|> Furkan ERDEM, bu chatbot'u geliştiren bir Bilgisayar Mühendisliği 3. sınıf öğrencisidir. <|endoftext|>",
    "<|user|> Bingöl Üniversitesi Bilgisayar Mühendisliği Bölüm Başkanı kimdir? <|chatbot|> Doç. Dr. NUH ALPASLAN, Bingöl Üniversitesi Bilgisayar Mühendisliği Bölüm Başkanıdır. <|endoftext|>",
    "<|user|> Bingöl Üniversitesi hakkında genel bilgi verir misin? <|chatbot|> Bingöl Üniversitesi'nin ana kampüsü Bingöl-Erzurum yolu üzerinde olup, şehir merkezinde de birimleri bulunmaktadır. Bingöl Üniversitesi bünyesinde 10 fakülte, 5 enstitü, 1 yüksekokul, 6 meslek yüksekokulu ve 24 civarında araştırma ve uygulama merkezi yer alır. Bingöl Üniversitesi'nin misyonlarından biri, nitelikli eğitim ve araştırmalar yaparak bölgenin sosyal ve ekonomik kalkınmasında öncü rol oynamak ve bilimsel üretim konusunda ülkenin önde gelen üniversitelerinden biri olmaktır. Bingöl Üniversitesi'nin vizyonu ise ulusal ve uluslararası alanda tercih edilen bir üniversite olmaktır. Bingöl Üniversitesi'nde öğrenciler için çeşitli sosyal, kültürel ve sportif faaliyetler sunan öğrenci kulüpleri, spor tesisleri, kütüphane ve sağlık hizmetleri gibi imkanlar da bulunmaktadır. <|endoftext|>"
]
print(f"{len(yeni_qa_metinleri)} adet yeni soru-cevap metni tanımlandı.")

# --- ADIM 2: 'turkish_polite_chat.csv' DOSYASINI OKU VE FORMATLA ---
formatlanmis_orijinal_diyaloglar = []
csv_dosya_yolu = 'turkish_polite_chat.csv'

print(f"\n'{csv_dosya_yolu}' dosyasındaki orijinal diyaloglar yükleniyor ve formatlanıyor...")
try:
    df = pd.read_csv(csv_dosya_yolu)
    print(f"'{csv_dosya_yolu}' başarıyla yüklendi. {len(df)} adet diyalog içeriyor.")
    for index, row in df.iterrows():
        user_text = str(row['user'])
        chat_text = str(row['chat'])
        if pd.isna(user_text) or pd.isna(chat_text) or not user_text.strip() or not chat_text.strip():
            # print(f"Uyarı: {index}. satırdaki diyalogda eksik veya boş veri var, atlanıyor.") # İsterseniz bu satırı açabilirsiniz
            continue
        formatted_dialogue = f"<|user|> {user_text.strip()} <|chatbot|> {chat_text.strip()} <|endoftext|>"
        formatlanmis_orijinal_diyaloglar.append(formatted_dialogue)
    print(f"{len(formatlanmis_orijinal_diyaloglar)} adet orijinal diyalog başarıyla formatlandı.")
except FileNotFoundError:
    print(f"HATA: '{csv_dosya_yolu}' bulunamadı. Lütfen dosya adını ve yolunu kontrol edin.")
    print("Orijinal diyaloglar yüklenemediği için sadece yeni eklenen metinlerle devam edilecek.")
except Exception as e:
    print(f"HATA: '{csv_dosya_yolu}' okunurken/işlenirken bir sorun oluştu: {e}")
    print("Orijinal diyaloglar yüklenemediği için işlemde sorun olabilir. Sadece yeni metinlerle devam edilecek.")

# --- ADIM 3: TÜM METİNLERİ BİRLEŞTİR ---
tum_metinler = formatlanmis_orijinal_diyaloglar + yeni_qa_metinleri
print(f"\nToplam metin sayısı (orijinal diyaloglar + yeni Q&A): {len(tum_metinler)}")

if not tum_metinler:
    print("HATA: İşlenecek hiç metin bulunamadı. Script sonlandırılıyor.")
    exit()

# --- ADIM 4: TÜM METİNLERİ TOKENİZE ET ---
print("\nTokenizasyon işlemi başlıyor...")
try:
    enc = tiktoken.get_encoding("gpt2")
    
    all_tokens_final = []
    for text_item in tum_metinler:
        tokens = enc.encode_ordinary(text_item) # _ordinary özel token'ları metin gibi işler
        all_tokens_final.extend(tokens)
    
    print(f"Başarıyla tokenize edildi!")
    print(f"Toplam token sayısı: {len(all_tokens_final)}")
    # print(f"İlk 20 token ID'si: {all_tokens_final[:20]}") # İsterseniz bu satırı açabilirsiniz

except ModuleNotFoundError:
    print("HATA: tiktoken kütüphanesi bulunamadı.")
    print("Lütfen terminalde 'pip install tiktoken' komutuyla kurun.")
    exit()
except Exception as e:
    print(f"HATA: Tokenizasyon sırasında bir sorun oluştu: {e}")
    exit()

if not all_tokens_final:
    print("HATA: Tokenizasyon sonucu boş. .bin dosyaları oluşturulamıyor. Script sonlandırılıyor.")
    exit()

# --- ADIM 5: TOKEN'LARI NUMPY ARRAY'İNE ÇEVİR VE EĞİTİM/DOĞRULAMA OLARAK BÖL ---
print("\nToken'lar numpy array'ine dönüştürülüyor ve eğitim/doğrulama setlerine ayrılıyor...")
try:
    all_tokens_np_final = np.array(all_tokens_final, dtype=np.uint16)
    
    n = len(all_tokens_np_final)
    train_cutoff = int(n * 0.9)
    
    train_data_final = all_tokens_np_final[:train_cutoff]
    val_data_final = all_tokens_np_final[train_cutoff:]

    print(f"Eğitim seti token sayısı (yeni): {len(train_data_final)}")
    print(f"Doğrulama seti token sayısı (yeni): {len(val_data_final)}")

except ValueError as ve:
    print(f"HATA: Token'lar numpy dizisine dönüştürülürken bir sorun oluştu: {ve}")
    print("Token ID'leriniz arasında 65535'ten büyük bir değer olabilir veya all_tokens_final listesi boş olabilir.")
    print(".bin dosyaları oluşturulamıyor. Script sonlandırılıyor.")
    exit()
except Exception as e:
    print(f"HATA: Numpy array oluşturma veya bölme sırasında bir sorun oluştu: {e}")
    exit()

# --- ADIM 6: YENİ EĞİTİM VE DOĞRULAMA DOSYALARINI KAYDET (train_final.bin, val_final.bin) ---
print("\nYeni eğitim ve doğrulama token'ları .bin dosyalarına kaydediliyor...")
try:
    # Çıktı dizinini train_config'den alalım (run_training.py'deki gibi)
    # Eğer bu script ayrı çalışıyorsa, out_dir'i burada tanımlayabilirsiniz
    # Şimdilik mevcut dizine kaydedelim.
    data_dir = '.' # veya train_config['data_dir']
    
    train_file_path = os.path.join(data_dir, 'train_final.bin')
    val_file_path = os.path.join(data_dir, 'val_final.bin')

    with open(train_file_path, 'wb') as f:
        train_data_final.tofile(f)
    print(f"Yeni eğitim token'ları '{train_file_path}' dosyasına başarıyla kaydedildi.")
    
    with open(val_file_path, 'wb') as f:
        val_data_final.tofile(f)
    print(f"Yeni doğrulama token'ları '{val_file_path}' dosyasına başarıyla kaydedildi.")
    
    print("\n--- TÜM VERİ HAZIRLAMA İŞLEMLERİ TAMAMLANDI! ---")


except Exception as e:
    print(f"HATA: Eğitim/doğrulama token'ları kaydedilirken bir sorun oluştu: {e}")