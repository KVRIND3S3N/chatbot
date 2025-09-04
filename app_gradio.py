import torch
import tiktoken
import gradio as gr
import os
from model import GPTConfig, GPT # model.py dosyanızdan (Karpathy'nin)


# ---- TEMEL AYARLAR ----
device = 'cuda' if torch.cuda.is_available() else 'cpu'
out_dir = 'out-turkish-chatbot'  # Modelinizin kaydedildiği klasör
# Kullanmak istediğiniz checkpoint dosyasının adı:
# Muhtemelen 350,000 iterasyonluk son eğitimden kalan 'best_model.pt' veya 'model_final.pt'
checkpoint_file_name = 'model_final.pt' # VEYA 'model_final.pt' - LÜTFEN KONTROL EDİN!

# ---- MODELİ YÜKLEME ----
print(f"'{checkpoint_file_name}' modeli '{out_dir}' klasöründen yükleniyor...")
model = None # Modeli başlangıçta None olarak ayarlayalım
gptconf = None # GPTConfig'i de None olarak ayarlayalım

try:
    ckpt_path = os.path.join(out_dir, checkpoint_file_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint dosyası bulunamadı: {ckpt_path}")
        
    checkpoint = torch.load(ckpt_path, map_location=device)
    
    # Model argümanlarını checkpoint'ten al (ÇOK ÖNEMLİ)
    if 'model_args' not in checkpoint:
        raise ValueError("Checkpoint dosyasında 'model_args' anahtarı bulunamadı! Model doğru kaydedilmemiş olabilir.")
    
    gptconf = GPTConfig(**checkpoint['model_args'])
    model = GPT(gptconf)
    
    state_dict = checkpoint['model_state_dict']
    # DDP ile eğitilmiş modeller için state_dict anahtarlarını düzeltme (nanoGPT'de var, biz DDP kullanmadık ama zararı olmaz)
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.eval() # Modeli değerlendirme (inference) moduna al
    model.to(device)
    print(f"Model ({checkpoint['iter_num']} iterasyon, {checkpoint['best_val_loss']:.4f} val loss ile) başarıyla '{device}' cihazına yüklendi.")
    print(f"Model parametreleri: {gptconf.n_layer} katman, {gptconf.n_head} kafa, {gptconf.n_embd} gömme boyutu")

except Exception as e:
    print(f"HATA: Model yüklenirken bir sorun oluştu: {e}")
    print("Lütfen checkpoint dosya yolunu ve içeriğini kontrol edin.")
    # Hata durumunda Gradio arayüzü model olmadan başlamasın diye script'i durdurabiliriz:
    # exit() 

# Tokenizer'ı yükle
enc = tiktoken.get_encoding("gpt2")
print("Tokenizer (gpt2) yüklendi.")

# ---- CEVAP ÜRETME FONKSİYONU ----
def predict(message, history):
    if model is None: # Eğer model yüklenemediyse hata mesajı göster
        return "HATA: Model yüklenemedi, lütfen konsolu kontrol edin ve script'i yeniden başlatın."

    # Sohbet geçmişini ve yeni mesajı birleştirerek model için uygun bir prompt oluştur
    # Modelimizin eğitildiği <|user|> ... <|chatbot|> ... <|endoftext|> formatını kullanalım
    full_prompt = ""
    for user_msg, ai_msg in history: # history = [[kullanıcı1, chatbot1], [kullanıcı2, chatbot2], ...]
        full_prompt += f"<|user|> {user_msg} <|chatbot|> {ai_msg} <|endoftext|>\n"
    full_prompt += f"<|user|> {message} <|chatbot|>" # En sona yeni kullanıcı mesajını ve chatbot sırasını ekle
    
    start_ids = enc.encode_ordinary(full_prompt) # _ordinary, özel token'ları metin gibi işler
    x = (torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...])

    # Metin üretme ayarları (bunlarla oynayarak farklı sonuçlar alabilirsiniz)
    max_new_tokens = 150   # Üretilecek maksimum yeni token
    temperature = 0.7    # Rastgelelik (0.2 daha kesin, 1.0 daha yaratıcı)
    top_k = 200          # En olası K token arasından seçim (0 ise hepsi)

    print(f"\nModele gönderilen prompt (metin): '{full_prompt}'")
    
    with torch.no_grad(): # Gradyan hesaplamasını kapat (inference için)
        y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
        generated_tokens = y[0].tolist() # Üretilen token ID'lerini Python listesine çevir
        
    # Üretilen token'ları metne çevir
    full_response_text = enc.decode(generated_tokens)
    print(f"Modelin tam çıktısı (prompt dahil): '{full_response_text}'")
    
    # Sadece chatbot'un en son cevabını ayıklamaya çalışalım
    # Bu kısım, modelinizin ürettiği formata göre daha zekice yapılmalı.
    try:
        # Modelin çıktısı prompt'u da içerir, o yüzden prompt'u çıktıdan çıkaralım
        # Ancak model.generate() bazen prompt'u tam olarak başına eklemeyebilir,
        # veya sadece yeni tokenları döndürebilir. nanoGPT'deki model.generate()
        # sadece yeni tokenları döndürür. O yüzden start_ids'in uzunluğunu kullanabiliriz.
        
        # Sadece yeni üretilen tokenların metnini alalım
        chatbot_response_tokens = generated_tokens[len(start_ids):] # Eğer model prompt'u tekrar etmiyorsa
        if not chatbot_response_tokens and generated_tokens: # Eğer model prompt'u da içeriyorsa
             if full_response_text.startswith(full_prompt): # Ve çıktı prompt ile başlıyorsa
                  response_only_text = full_response_text[len(full_prompt):]
             else: # Bazen generate() prompt'u tam olarak başına eklemez, daha karmaşık ayıklama gerekebilir
                  # En güvenlisi, <|chatbot|> sonrası ilk <|endoftext|> veya <|user|> a kadar almak
                  # VEYA model.generate() sadece yeni tokenları döndürüyorsa direkt enc.decode(y[0].tolist()) yapılır.
                  # Karpathy'nin model.generate() sadece yeni tokenları döndürür.
                  chatbot_response_tokens = y[0].tolist() # Eğer generate sadece yeni tokenları veriyorsa
                  response_only_text = enc.decode(chatbot_response_tokens)

        else: # Eğer generate sadece yeni tokenları veriyorsa
            response_only_text = enc.decode(chatbot_response_tokens)

        # Olası <|endoftext|> veya yeni <|user|> belirteçlerini temizle
        if "<|endoftext|>" in response_only_text:
            response_only_text = response_only_text.split("<|endoftext|>")[0]
        if "<|user|>" in response_only_text: # Chatbot kendi kendine yeni user prompt'u üretmesin
            response_only_text = response_only_text.split("<|user|>")[0]
        
        chatbot_answer = response_only_text.strip()

    except Exception as e:
        print(f"Cevap ayıklanırken hata: {e}")
        # Hata durumunda, en azından modelin ürettiği ham yeni tokenları verelim (eğer varsa)
        chatbot_answer = enc.decode(y[0].tolist()).strip() if 'y' in locals() else "Bir hata oluştu."

    print(f"Chatbot'un ayıklanmış cevabı: '{chatbot_answer}'")
    return chatbot_answer


# ---- GRADIO ARAYÜZÜNÜ OLUŞTURMA VE BAŞLATMA ----
print("\nGradio arayüzü oluşturuluyor...")
iface = gr.ChatInterface(
    fn=predict,  # Cevap üretme fonksiyonumuz
    title="Türkçe NanoGPT Chatbot Denemesi",
    description="Furkan ERDEM tarafından nanoGPT ile geliştirilen chatbot. (Model: 7.62M parametre, 350k iterasyon eğitimli)",
    examples=[  # Kullanıcıların tıklayıp deneyebileceği örnek sorular
        ["Merhaba, nasılsın?"], 
        ["Yeni müzikler keşfetmek istiyorum, önerin var mı?"], 
        ["Bu akşam film izlemek istiyorum, ne tavsiye edersin?"],
        # Kendi eklediğimiz Soru-Cevapları da örnek olarak ekleyebiliriz:
        ["Yapay zeka neden önemli bir teknolojidir? "],
        ["Yapay zekanın etik sorunları nelerdir?"],
        ["Chatbotlar müşteri hizmetlerinde nasıl çalışır? "]
    ],
    chatbot=gr.Chatbot(height=600, label="Sohbet Penceresi"), # Sohbet geçmişinin görüneceği alan
    textbox=gr.Textbox(placeholder="Sorunuzu buraya yazın ve Enter'a basın veya Gönder butonunu kullanın...", container=False, scale=7, label="Mesajınız"), # Kullanıcının mesaj yazdığı alan
    # Aşağıdaki buton özelleştirmelerini kaldırdık, Gradio varsayılanları kullanacak:
     submit_btn="Gönder",
    # clear_btn="Temizle",
    # retry_btn=None, 
    # undo_btn=None   
)

print("Gradio arayüzü başlatılıyor... Lütfen tarayıcınızda açılan adresi ziyaret edin.")
print("Sergide başkalarıyla paylaşmak için 'share=True' opsiyonunu kullanabilirsiniz: iface.launch(share=True)")
iface.launch(share=True) # Yerel olarak çalıştırır. Paylaşmak için iface.launch(share=True) yapın.