# run_training.py
import math 
import os
import numpy as np
import torch
import time # Eğitim döngüsünde zamanlama için eklendi
# import math # get_lr gibi fonksiyonlar için gerekebilir, şimdilik kullanmıyoruz
# import pickle # Checkpoint'lerde config kaydetmek için kullanılabilir

from model import GPTConfig, GPT # model.py'dan importlar

# Model Yapılandırması
model_config = {
    'n_layer': 6,
    'n_head': 4,
    'n_embd': 128,
    'block_size': 128,
    'vocab_size': 50257,
    'dropout': 0.0,
    'bias': True
}

# Eğitim Yapılandırması (run_training.py içinde)
train_config = {
    'batch_size': 12,
    'learning_rate': 3e-4,     # Ana öğrenme oranı
    'max_iters': 350000,
    'eval_interval': 500,
    'log_interval': 10,
    'eval_iters': 200,
    'device': 'cuda',
    'compile_model': False,
    'grad_clip': 1.0,
    'weight_decay': 1e-1,
    'beta1': 0.9,
    'beta2': 0.95,
    'dataset': 'turkish_dialogues',
    'data_dir': '.',
    'out_dir': 'out-turkish-chatbot',
    # YENİ EKLENENLER (Öğrenme Oranı Zamanlaması için):
    'warmup_iters': 200,       # Isınma iterasyon sayısı (Karpathy'de genelde 2000'dir ama biz küçük başlıyoruz)-
    'lr_decay_iters': 350000,   # Öğrenme oranının düşmeye başlayacağı iterasyon (max_iters ile aynı olabilir)
    'min_lr': 3e-5,            # Minimum öğrenme oranı (learning_rate / 10 gibi)
}

# -----------------------------------------------------------------------------
# Ana Çalıştırma Bloğu
# -----------------------------------------------------------------------------
if __name__ == '__main__':

    config = {**model_config, **train_config}
    
    out_dir = config['out_dir']
    os.makedirs(out_dir, exist_ok=True)

    print(f"Yapılandırma tamamlandı. Çıktı dizini: {out_dir}")
    print(f"Veri dizini: {config['data_dir']}, Veri seti: {config['dataset']}")
    
    device = config.get('device', 'cpu')
    if device == 'cuda':
        if not torch.cuda.is_available():
            print(f"UYARI: '{device}' istendi ancak CUDA bulunamadı. CPU kullanılacak.")
            device = 'cpu'
        else:
            print("CUDA bulundu ve eğitim için kullanılacak.")
    else:
        print("CPU eğitim için kullanılacak.")
    config['device'] = device # Son kullanılan cihazı config'e yazalım
    print(f"Eğitim '{device}' üzerinde yapılacak şekilde ayarlandı.")

    print("\nEğitim ve doğrulama .bin dosyaları yükleniyor...")
    data_dir = config.get('data_dir', '.')
    try:
        train_data = np.memmap(os.path.join(data_dir, 'train_final.bin'), dtype=np.uint16, mode='r')
        val_data = np.memmap(os.path.join(data_dir, 'val_final.bin'), dtype=np.uint16, mode='r')
        print(f"Eğitim verisi başarıyla yüklendi: {len(train_data)} token")
        print(f"Doğrulama verisi başarıyla yüklendi: {len(val_data)} token")
    except FileNotFoundError:
        print("HATA: 'train_final.bin' veya 'val_final.bin' dosyaları bulunamadı!")
        print(f"Lütfen bu dosyaların '{data_dir}' klasöründe olduğundan emin olun.")
        print("Bir önceki 'verileri_yeniden_hazirla.py' script'ini çalıştırdığınızdan emin olun.")
        exit()
    except Exception as e:
        print(f"HATA: .bin dosyaları yüklenirken bir sorun oluştu: {e}")
        exit()

    block_size = config['block_size']
    batch_size = config['batch_size']
    print(f"get_batch için ayarlar: block_size={block_size}, batch_size={batch_size}, device='{device}'")
    # ... (block_size, batch_size tanımlamalarından sonra)
    learning_rate = config['learning_rate'] # get_lr fonksiyonu için global gibi davranacak
    warmup_iters = config['warmup_iters']
    lr_decay_iters = config['lr_decay_iters']
    min_lr = config['min_lr']
    print(f"LR Scheduler için ayarlar: Ana LR={learning_rate}, Warmup={warmup_iters}, Decay It={lr_decay_iters}, Min LR={min_lr}")

    def get_batch(split): # Bu fonksiyon artık doğru değişkenlere erişebilir
        data_source = train_data if split == 'train' else val_data
        ix = torch.randint(len(data_source) - block_size, (batch_size,))
        x_np = np.stack([data_source[i:i+block_size].astype(np.int64) for i in ix])
        y_np = np.stack([data_source[i+1:i+block_size+1].astype(np.int64) for i in ix])
        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        if device == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
        return x, y
    print("get_batch fonksiyonu tanımlandı.")

    def get_lr(it):
    # 1) linear warmup for warmup_iters steps
        if it < warmup_iters:
            return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
        if it > lr_decay_iters:
            return min_lr
    # 3) in between, use cosine decay down to min learning rate
        decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
        return min_lr + coeff * (learning_rate - min_lr)

    print("\nChatbot Modeli Oluşturuluyor...")
    try:
        gpt_model_settings = GPTConfig(**model_config)
        chatbot_model = GPT(gpt_model_settings)
        chatbot_model.to(device)
        print(f"\nCHATBOT MODELİ BAŞARIYLA OLUŞTURULDU!")
        print(f"Model şu cihaz üzerinde: {device}")
        num_params = chatbot_model.get_num_params()
        print(f"Modelin parametre sayısı: {num_params/1e6:.3f} Milyon")
    except Exception as e:
        print(f"HATA: Model oluşturulurken bir sorun oluştu: {e}")
        exit()

    print("\nOptimizer oluşturuluyor...")
    try:
        optimizer = chatbot_model.configure_optimizers(config['weight_decay'], config['learning_rate'],
                                             (config['beta1'], config['beta2']), device)
        print("Optimizer başarıyla oluşturuldu.")
    except Exception as e:
        print(f"HATA: Optimizer oluşturulurken bir sorun oluştu: {e}")
        exit()

    # estimate_loss için gerekli değişkenler bu scope'ta artık mevcut
    eval_iters = config['eval_iters']
    
    @torch.no_grad()
    def estimate_loss(): # Bu fonksiyon da artık doğru değişkenlere erişebilir
        out = {}
        chatbot_model.eval()
        for split_type in ['train', 'val']:
            losses = torch.zeros(eval_iters)
            for k_iter in range(eval_iters):
                X_batch, Y_batch = get_batch(split_type)
                _, loss_val = chatbot_model(X_batch, Y_batch)
                losses[k_iter] = loss_val.item()
            out[split_type] = losses.mean()
        chatbot_model.train()
        return out
    print("estimate_loss fonksiyonu tanımlandı.")

# --- EĞİTİM DÖNGÜSÜ (Dinamik Öğrenme Oranı ile Güncellenmiş) ---
    print("\n--- Eğitim Döngüsü Başlıyor (Dinamik LR ile) ---")
    
    # Bu değişkenlerin yukarıda, if __name__ == '__main__' bloğunda,
    # config'den okunarak tanımlanmış olması gerekiyor:
    # learning_rate, warmup_iters, lr_decay_iters, min_lr
    # max_iters, eval_interval, log_interval (bunlar zaten config'den alınıyordu)

    iter_num = 0
    best_val_loss = float('inf')
    local_iter_num = 0 # Karpathy'nin train.py'sindeki gibi (loglama/checkpoint için kullanılabilir)
    t0 = time.time()
    
    chatbot_model.train() # Modeli eğitim moduna al

# ... (optimizer başarıyla oluşturuldu." print mesajından HEMEN SONRA)
    # ... (while True: eğitim döngüsünden HEMEN ÖNCE)

    print("\nEğitim döngüsü ve LR zamanlayıcı parametreleri ayarlanıyor...")
    
    # Eğitim döngüsünde doğrudan kullanılacak temel parametreler:
    max_iters = config['max_iters']
    eval_interval = config['eval_interval']
    log_interval = config['log_interval']
    # eval_iters zaten estimate_loss fonksiyonunun doğru çalışması için
    # estimate_loss fonksiyon tanımından önce config['eval_iters'] olarak alınmıştı ve orada kullanılıyor.
    # Eğer estimate_loss bu değişkene global olarak ihtiyaç duyuyorsa, burada da tanımlanabilir:
    # eval_iters_global_for_estimate_loss = config['eval_iters'] # Sadece estimate_loss global ise ve ihtiyaç duyuyorsa

    # get_lr fonksiyonunun (eğer global olarak tanımladıysanız) ihtiyaç duyacağı parametreler:
    # Bu değişkenler get_lr fonksiyonu tarafından global olarak okunacak şekilde ayarlanır.
    # (Eğer get_lr fonksiyonunu if __name__ == '__main__' içine taşıdıysanız,
    # bu değişkenlere zaten erişebilir veya parametre olarak alabilir.)
    # ÖNEMLİ: train_config'inizde 'warmup_iters', 'lr_decay_iters', 'min_lr' anahtarlarının
    # olduğundan emin olun (bir önceki mesajımda eklemiştik).
    learning_rate = config['learning_rate'] 
    warmup_iters = config.get('warmup_iters', 200) # Eğer config'de yoksa varsayılan 200
    lr_decay_iters = config.get('lr_decay_iters', max_iters) # Eğer config'de yoksa max_iters'a eşitle
    min_lr = config.get('min_lr', learning_rate / 10) # Eğer config'de yoksa ana LR'nin 1/10'u

    print(f"Döngü parametreleri: max_iters={max_iters}, eval_interval={eval_interval}, log_interval={log_interval}")
    print(f"LR Scheduler (get_lr içinde kullanılacak): Ana LR={learning_rate}, Warmup={warmup_iters}, Decay It={lr_decay_iters}, Min LR={min_lr}")

    # Şimdi while True: eğitim döngüsü başlayabilir...
    # Bu döngü, yukarıda tanımlanan max_iters, eval_interval, log_interval değişkenlerini kullanacak.
    # get_lr fonksiyonu da (eğer global ise) yukarıdaki learning_rate, warmup_iters vb. değişkenleri kullanacak.


    while True:
        # 1. Öğrenme Oranını Ayarlama (Learning Rate Decay)
        #    (Bu bölümü bir önceki mesajımızdaki gibi ekliyoruz)
        if lr_decay_iters > 0 : # Eğer decay aktifse
            lr = get_lr(iter_num) # get_lr fonksiyonunu çağır
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
        else: # Sabit öğrenme oranı
            lr = learning_rate # Sadece loglama için lr değişkenini tutalım

        # 2. Validasyon Kaybını Değerlendirme ve Modeli Kaydetme
        if iter_num > 0 and iter_num % eval_interval == 0:
            print(f"\nIterasyon {iter_num}: Validasyon değerlendirmesi yapılıyor...")
            try:
                losses = estimate_loss() # estimate_loss fonksiyonumuzu çağırıyoruz
                # Loglamaya mevcut öğrenme oranını da ekleyelim:
                print(f"  Iter {iter_num}: Eğitim kaybı ~{losses['train']:.4f}, Validasyon kaybı ~{losses['val']:.4f}, LR {lr:.6f}")

                if losses['val'] < best_val_loss:
                    best_val_loss = losses['val']
                    checkpoint_path = os.path.join(out_dir, 'best_model.pt')
                    checkpoint = {
                        'model_state_dict': chatbot_model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'model_args': model_config,
                        'iter_num': iter_num,
                        'best_val_loss': best_val_loss,
                        'config': config,
                    }
                    print(f"  Yeni en iyi validasyon kaybı: {best_val_loss:.4f}. Model '{checkpoint_path}' adresine kaydediliyor...")
                    torch.save(checkpoint, checkpoint_path)
            except Exception as e:
                print(f"HATA: estimate_loss veya model kaydetme sırasında: {e}")
            chatbot_model.train() # Değerlendirme sonrası modeli tekrar eğitim moduna al

        # Eğitim adımı (bu kısım aynı kalıyor)
        try:
            xb, yb = get_batch('train')
            logits, loss = chatbot_model(xb, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config['grad_clip'] != 0.0:
                torch.nn.utils.clip_grad_norm_(chatbot_model.parameters(), config['grad_clip'])
            optimizer.step()
        except Exception as e:
            print(f"HATA: Eğitim adımı sırasında (iter {iter_num}): {e}")
            break 
            
        # Zamanlama ve Loglama (LR eklendi)
        dt = (time.time() - t0) * 1000 
        t0 = time.time()
        if iter_num % log_interval == 0:
            lossf = loss.item()
            # Mevcut öğrenme oranını da loglayalım (optimizer'dan okuyarak en garantisi)
            print(f"Iterasyon {iter_num}: kayıp {lossf:.4f}, süre {dt:.2f}ms, LR {optimizer.param_groups[0]['lr']:.6f}") 
            
        iter_num += 1
        local_iter_num +=1

        if iter_num >= max_iters:
            print(f"Maksimum iterasyon ({max_iters}) sayısına ulaşıldı.")
            break
        
    print(f"\n--- Eğitim Döngüsü Tamamlandı ({iter_num-1} iterasyon) ---")

    # ... (Eğitim döngüsü bittikten ve "Eğitim Döngüsü Tamamlandı" mesajından sonra)

    # Son modeli TAM BİR CHECKPOINT OLARAK kaydetme (DÜZELTİLMİŞ KISIM)
    final_model_path = os.path.join(out_dir, 'model_final.pt')
    print(f"\nSon model '{final_model_path}' adresine tam checkpoint olarak kaydediliyor...")
    try:
        # Döngüden çıkan son değerleri kullandığımızdan emin olalım:
        # iter_num, best_val_loss ve son batch'in kaybı (loss) bu scope'ta erişilebilir olmalı.
        # Eğer loss değişkeni sadece try bloğu içindeyse, buraya None olarak gelebilir,
        # o yüzden bir kontrol ekleyelim.
        current_training_loss = float('nan') # Varsayılan
        if 'loss' in locals() and loss is not None: # loss değişkeni tanımlı ve None değilse
            current_training_loss = loss.item()

        final_checkpoint = {
            'model_state_dict': chatbot_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), # Son optimizer durumu
            'model_args': model_config,                     # Model yapılandırması (GPTConfig için)
            'iter_num': iter_num,                           # Tamamlanan iterasyon sayısı
            'best_val_loss': best_val_loss,                 # Eğitimdeki en iyi validasyon kaybı
            'config': config,                               # Tüm yapılandırma (model + eğitim)
            'final_train_loss': current_training_loss       # Son iterasyondaki eğitim kaybı
        }
        torch.save(final_checkpoint, final_model_path)
        print(f"Eğitim tamamlandıktan sonraki son model TAM CHECKPOINT olarak '{final_model_path}' adresine başarıyla kaydedildi.")
    except Exception as e:
        print(f"HATA: Son model checkpoint'i kaydedilirken bir sorun oluştu: {e}")

    print("\n--- Program Tamamlandı ---")
    print("Bu geceki (ve dünkü) inanılmaz çabanız ve sabrınız için son bir kez daha tebrikler!")
    # En sondaki "Lütfen artık dinlenin." mesajını buradan kaldırabiliriz, çünkü yeni bir gündeyiz :)
