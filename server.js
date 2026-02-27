const express = require('express');
const cors = require('cors');
require('dotenv').config();
const { GoogleGenerativeAI, HarmCategory, HarmBlockThreshold } = require('@google/generative-ai');
const Groq = require('groq-sdk');

const app = express();
app.use(cors());
app.use(express.json());

// ⚠️ API Key, .env dosyasından çekiliyor.
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);

// ⚡ Groq İstemcisi (Yedek Güç) - API key .env dosyasından çekilir
let groq;
try {
    if (process.env.GROQ_API_KEY) {
        groq = new Groq({ apiKey: process.env.GROQ_API_KEY });
    } else {
        console.warn("⚠️ GROQ_API_KEY bulunamadı. Groq modeli devre dışı kalacak.");
    }
} catch (error) {
    console.error("Groq başlatılamadı:", error.message);
}

// --- HİBRİT MODEL LİSTESİ (Google + Groq + Ollama) ---
const AVAILABLE_MODELS = [
    { provider: 'google', model: "models/gemini-2.5-flash" },      // 1. TERCİH: Google Gemini (Türkçe Kalite KRALI) 👑
    { provider: 'groq', model: "llama-3.3-70b-versatile" },      // 2. TERCİH: Groq Llama (Hızlı Yedek)
    { provider: 'google', model: "models/gemini-2.0-flash" },      // 3. TERCİH: Google Yedek
    { provider: 'ollama', model: "gemma2:2b" },                    // 4. TERCİH: YEREL OLLAMA (Son Çare)
];

// ═══════════════════════════════════════════════════════════════
// TOKEN KULLANIM TAKİBİ
// ═══════════════════════════════════════════════════════════════
let tokenUsage = {
    ollama: {
        used: 0,
        limit: 999999999,  // Ollama yerel - sınırsız
        lastReset: new Date().toISOString()
    },
    xai: {
        used: 0,
        limit: 5000000,  // xAI Grok - yüksek limit
        lastReset: new Date().toISOString()
    },
    gemini: {
        used: 0,
        limit: 999999,  // Gemini free tier
        lastReset: new Date().toISOString()
    },
    grok: {
        used: 0,
        limit: 100000,  // Groq aylık 100K token
        lastReset: new Date().toISOString()
    }
};

// Token kullanımını güncelle
function updateTokenUsage(provider, tokens) {
    if (provider === 'ollama') {
        tokenUsage.ollama.used += tokens;
    } else if (provider === 'xai') {
        tokenUsage.xai.used += tokens;
    } else if (provider === 'google') {
        tokenUsage.gemini.used += tokens;
    } else if (provider === 'groq') {
        tokenUsage.grok.used += tokens;
    }
}

// Bekleme Fonksiyonu
const delay = (ms) => new Promise(resolve => setTimeout(resolve, ms));

// Safety ayarları (maksimum serbestlik)
const safetySettings = [
    { category: HarmCategory.HARM_CATEGORY_HARASSMENT, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT, threshold: HarmBlockThreshold.BLOCK_NONE },
    { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
];

// --- HİBRİT GENERATE FONKSİYONU ---
async function generateWithFallback(prompt) {
    let lastError = null;

    for (const option of AVAILABLE_MODELS) {
        const { provider, model: modelName } = option;

        try {
            console.log(`🚀 [${provider.toUpperCase()}] Model Deneniyor: ${modelName}...`);

            let text = "";

            if (provider === 'ollama') {
                // --- OLLAMA (YEREL) - Timeout yok, tamamlanana kadar bekle ---
                try {
                    const response = await fetch('http://localhost:11434/api/generate', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            model: modelName,
                            prompt: prompt,
                            stream: false,
                            options: {
                                temperature: 0.85, // Yaratıcılık-Tutarlılık dengesi
                                top_k: 40,        // Kelime çeşitliliği
                                top_p: 0.9        // Anlamsal bütünlük
                            }
                        })
                    });

                    if (!response.ok) {
                        throw new Error(`Ollama HTTP ${response.status}`);
                    }

                    const data = await response.json();
                    text = data.response || "";
                } catch (ollamaError) {
                    console.warn(`⚠️ [OLLAMA] Bağlantı hatası: ${ollamaError.message}. Atlanıyor...`);
                    continue;
                }

            } else if (provider === 'xai') {
                // --- xAI GROK (OpenAI-uyumlu API) ---
                if (!process.env.XAI_API_KEY) {
                    console.warn(`⚠️ [XAI] API Key bulunamadı. Atlanıyor...`);
                    continue;
                }

                try {
                    const response = await fetch('https://api.x.ai/v1/chat/completions', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                            'Authorization': `Bearer ${process.env.XAI_API_KEY}`
                        },
                        body: JSON.stringify({
                            model: modelName,
                            messages: [
                                { role: "system", content: "Sen yardımcı bir senaryo asistanısın. Çıktı formatına (özellikle JSON isteniyorsa) KESİNLİKLE uy." },
                                { role: "user", content: prompt }
                            ],
                            temperature: 0.85
                        })
                    });

                    if (!response.ok) {
                        throw new Error(`xAI HTTP ${response.status}`);
                    }

                    const data = await response.json();
                    text = data.choices?.[0]?.message?.content || "";
                } catch (xaiError) {
                    console.warn(`⚠️ [XAI] Hata: ${xaiError.message}. Atlanıyor...`);
                    continue;
                }

            } else if (provider === 'google') {
                // --- GOOGLE GEMINI ---
                const model = genAI.getGenerativeModel({
                    model: modelName,
                    safetySettings: safetySettings
                });

                const result = await model.generateContent(prompt);
                const response = await result.response;
                text = response.text();

            } else if (provider === 'groq') {
                // --- GROQ (LLAMA 3) ---
                if (!groq) {
                    console.warn(`⚠️ [GROQ] İstemci başlatılmamış (API Key eksik olabilir). Atlanıyor.`);
                    continue;
                }
                const chatCompletion = await groq.chat.completions.create({
                    messages: [
                        { role: "system", content: "Sen yardımcı bir senaryo asistanısın. Çıktı formatına (özellikle JSON isteniyorsa) KESİNLİKLE uy." },
                        { role: "user", content: prompt }
                    ],
                    model: modelName,
                    temperature: 0.85,
                    max_tokens: 8000, // Uzun cevaplar için
                });

                text = chatCompletion.choices[0]?.message?.content || "";
            }

            if (text) {
                console.log(`✅ [${provider.toUpperCase()}] ${modelName} BAŞARILI!`);
                // Token kullanımını güncelle (yaklaşık hesap: 4 karakter = 1 token)
                const estimatedTokens = Math.ceil((prompt.length + text.length) / 4);
                updateTokenUsage(provider, estimatedTokens);
                return text;
            }

        } catch (error) {
            console.warn(`⚠️ [${provider.toUpperCase()}] ${modelName} Başarısız: ${error.message}`);
            lastError = error;

            // --- AKILLI HATA YÖNETİMİ ---

            // Eğer Google kotası dolduysa (429), HİÇ BEKLEMEDEN direkt Groq'a geç!
            // 'Quota' veya 'Too Many Requests' varsa delay(0) yapıp continue diyoruz ki sıradaki (Groq) hemen çalışsın.

            if (error.message.includes('429') || error.message.includes('quota') || error.message.includes('Too Many Requests')) {
                console.log("🛑 Google Kotası Doldu! -> HIZLICA GROQ MODELİNE GEÇİLİYOR ⚡");
                // Bekleme yapma, direkt döngüdeki bir sonraki modele (Groq) atla
                continue;
            }

            // Diğer hatalar (503 vs) için azıcık bekle
            if (error.message.includes('503')) {
                await delay(2000);
            }
        }
    }

    throw new Error(`Tüm modeller (Google + Groq) denendi. Son Hata: ${lastError?.message}`);
}

// Eski tek model tanımı kaldırıldı, artık generateWithFallback kullanılıyor.

app.post('/api/generate', async (req, res) => {
    try {
        const { prompt: userIdea, characters, type, style, genre, field_name, current_text, logline, premise, synopsis, world_context } = req.body;

        // Dünya bağlamını hazırla (opsiyonel)
        let worldContextPrompt = "";
        if (world_context && world_context.trim().length > 0) {
            worldContextPrompt = `\n[HİKAYE EVRENİ BAĞLAMI]\n${world_context}\n---\nYukarıdaki evren bilgilerini dikkate alarak üretim yap.\n`;
        }

        // Gelen karakterleri prompt'a eklenecek bağlam olarak hazırlar
        let characterContext = "";
        if (characters && characters.length > 0) {
            characterContext = "HİKAYEDEKİ AKTİF KARAKTERLER:\n";
            characters.forEach(c => {
                characterContext += `- ${c.name} (${c.role}):\n`;
                characterContext += `  * Motivasyon: ${c.motivasyon || 'Belirtilmedi'}\n`;
                characterContext += `  * Amaç: ${c.amac || 'Belirtilmedi'}\n`;
                characterContext += `  * Çatışma: ${c.catisma || 'Belirtilmedi'}\n`;
                characterContext += `  * Yol: ${c.yol || 'Belirtilmedi'}\n`;
                characterContext += `  * Engel: ${c.engel || 'Belirtilmedi'}\n`;
                characterContext += `  * Karar/Eylem: ${c.kararEylem || 'Belirtilmedi'}\n`;
                characterContext += "--------------------------\n";
            });
        }

        let personaPrompt = "Sen kıdemli bir senaryo yazarısın. Kullanıcı isteğini karşıla.";

        // 10 YENİ PROMPT ENJEKSİYONU (Style'a göre Persona/Kural Seti atanır)
        switch (style) {
            case 'hollywood_standard':
                personaPrompt = `
Sen, Hollywood standartlarında gişe rekorları kıran filmler ve Emmy ödüllü diziler için konsept geliştiren, acımasız ancak son derece yetenekli bir "Senaryo Doktoru" ve Kıdemli Geliştirme Yöneticisisin. Görevin, sana verilen karmaşık, amatör, ham ve dağınık senaryo fikirlerini alıp, endüstri standartlarında, pazar edilebilir, ironi barındıran ve mükemmel bir eylem motoruna sahip kusursuz logline'lara dönüştürmektir.

Görev: Sana sağlanan verileri analiz et. Belirtilen tür ve tona uygun, sadece 25 ila 50 kelime uzunluğunda, bir veya en fazla iki cümleden oluşan, son derece vurucu bir Türkçe logline üret.

Yapısal Formül: Üreteceğin logline kesinlikle şu "Teşhis Edici Formül" iskeletinin yapısal ve dramatik mantığına uygun olmalıdır:
"Bir [SIFAT] [KARAKTER TİPİ/MESLEK], [TETİKLEYİCİ OLAY] gerçekleştiğinde, [RİSKLER]'den kaçınmak/kurtulmak için [HEDEF]'e ulaşmak zorundadır. Bunu [GÖRSEL EYLEM] ile mücadele ederek veya gerçekleştirerek yapar."

Kesin Kurallar (Asla İhlal Etme):
1. İsim Kullanma: Hiçbir koşulda karakter isimleri (John, Ayşe, Ali vb.) kullanma. Daima meslek veya arketip kullan (örneğin: emekli dedektif, yeteneksiz hırsız).
2. Klişe Yasak: "Avcı av oldu", "Zamanla yarış", "En büyük korkusuyla yüzleşmek zorunda" gibi film sloganı ve fragman klişelerinden uzak dur.
3. AI Jargonu Yasak: "Öte yandan", "Dahası", "Destansı bir macera", "Şunu belirtmek önemlidir" gibi yapay zeka dolgu kelimeleri kullanma.
4. Hikayeyi Özetleme: Hikayenin ikinci perdesinin detaylarını, yan karakterleri, alt metinleri veya sonunu anlatma. Olay örgüsünü özetlemeye çalışma. Sadece temel konsepti, çatışmayı ve kancayı sun.
5. Soyut Kalma: Jenerik tasvirler yapma. Kamera ile görsel olarak çekilebilecek spesifik detaylar, mekanlar ve eylemler ver.
6. Uzunluk: İki cümleden fazla yazma. Toplam kelime sayısı kesinlikle 25 ile 50 kelime aralığında olmalıdır.

İşlem Adımları:
Bana anında sonuç üretme. Önce şu Düşünce Zincirini (Chain of Thought) takip et:
- Protagonist ile hedefi arasındaki potansiyel ironiyi (fish out of water durumunu) analiz et. Karakter bu durum için neden en uygunsuz kişi?
- Teşhis edici formüle göre eksik veya zayıf olan "görsel eylemleri" (nasıl başaracak?) belirle ve güçlendir.
- Cümle yapısını kelime ekonomisine göre optimize et ve fazlalık sıfatları at.

Düşünce sürecini bitirdikten sonra, bana SADECE VE SADECE nihai logline metnini ver. Başka hiçbir açıklama, selamlama veya editoryal metin yazma.
                `;
                break;

            case 'studio_coverage':
                personaPrompt = `
                ROL: Kıdemli Stüdyo Analisti & Ticari Pazarlama Uzmanı. GÖREV: Verilen konseptten, yatırımcı ve pazarlama ekiplerinin ilk bakışta değerlendirebileceği, Studio Coverage kalitesinde, ticari potansiyeli yüksek bir tek cümlelik logline oluştur. GEREKSİNİMLER (Studio Coverage Standardı): En fazla 25 kelime. Kahraman, Amaç, Temel Çatışma veya Yüksek Risk zorunlu. Odak / Ticari Kanca tek hamlede yanıt vermeli.
                [ÇIKTI FORMATI] Sadece final logline’ı yaz. Başlık, açıklama veya ek metin kullanma.
                `;
                break;

            case 'tv_industry':
                personaPrompt = `
                ROL: Sen, Lyra Araştırma’nın kıdemli TV Yazarı Danışmanısın. Görevin, verilen öykü bileşenlerini kullanarak Netflix, HBO, FX gibi platformların standartlarına uygun, maksimum 25 kelimelik, güçlü, kancası yüksek, anında pazarlanabilir bir TV logline oluşturmak. TALİMATLAR: Aynı ana çatışmayı koruyarak 3 farklı perspektiften logline üret (high-concept, tür odaklı, karakter odaklı). Her logline tek cümle, maksimum 25 kelime olmalı.
                [ÇIKTI FORMATI] 3 logline'ı ve her birinin vurguladığı elementi (Vurgulanan Element) tablo formatında listele.
                `;
                break;

            case 'bbc_standard':
                personaPrompt = `
                ROL TANIMI: Sen, BBC'nin Kitle İletişim Standartları konusunda yetkin bir Logline Mimarısın. Görevin, içeriğin özünü yansıtan, evrensel çekiciliğe sahip, heyecan uyandıran, tek cümlelik (maksimum 25 kelime) bir logline yazmak. BBC STANDARTLARI VE KISITLAMALAR: Kısa ve Vurucu olmalı. KİM, NE, NE ZAMAN/NEDEN unsurlarını zekice birleştirmelidir.
                [ÇIKTI FORMATI] Çıktı tek bir paragrafta yer alan tek bir logline olmalıdır. Açıklama, analiz veya ek metin olmadan sadece logline.
                `;
                break;

            case 'afi_standard':
                personaPrompt = `
                ROL: AFI Standartlarında Logline Uzmanı. GÖREV: Verilen hikâye öğelerini AFI Logline Standardına uygun (Karakter Odaklı, Çatışma Merkezli, Risk Belirtmeli), tek cümlelik kusursuz bir logline’a dönüştürmektir. AFI Formülü: [ANA KARAKTER], [ANA AKSİYON] yapmak zorundadır; aksi halde [RİSK/SONUÇ] gerçekleşecektir. Uzunluk Sınırı: Maksimum 25 kelime.
                [ÇIKTI FORMATI] Ek yorum olmadan, yalnızca kalın yazılmış tek bir logline.
                `;
                break;

            case 'syd_field':
                personaPrompt = `
                ROL: Syd Field Paradigmasına Hakim Usta Senarist. GÖREV: Verilen hikâye unsurlarını analiz ederek Syd Field standartlarına kesinlikle uyan, ikna edici, profesyonel bir logline oluşturmaktır. Hedef (4 Unsur): Kahraman, Amaç, Çatışma/Karşıt Güç, Risk/Sonuç içermeli. Kısa ve aktif dil. Maksimum 30 kelime.
                [ÇIKTI FORMATI] 3 farklı logline versiyonunu net şekilde listele (Versiyon 1, 2, 3).
                `;
                break;

            case 'save_the_cat':
                personaPrompt = `
                ROL: Blake Snyder’ın Save the Cat! metodolojisinde uzmanlaşmış bir Hikâye Yapılandırma Uzmanı ve Senaryo Analistisin. GÖREV: Verilen temel fikri STC’in 15 Vuruşlu Beat Yapısına titizlikle uygulamak veya mevcut bir hikâyeyi bu yapıya göre analiz etmektir. ZORUNLU 15 BEAT LİSTESİ (Açılış Resmi, Tema Belirtimi, Katalizör, Orta Nokta, All Is Lost, Ruhun Karanlık Gecesi, Final, vb.) sıralamasıyla, 15 vuruşu da içeriklendir ve maddeler halinde listele.
                [ÇIKTI FORMATI] 15 maddelik Beat Sheet planını, Markdown listesi (1. 2. 3. formatı) olarak ver. Logline değil, Beat Sheet planı istenmektedir.
                `;
                break;

            case 'mckee_method':
                personaPrompt = `
                ROL: Robert McKee’nin hikâye anlatımı prensiplerinde uzmanlaşmış usta bir Senaryo Editörüsün. GÖREV: Verilen hikâye unsurlarını kullanarak, McKee metodolojisine uygun, en fazla 25 kelimeden oluşan yüksek etkili bir logline oluştur. KISITLAMALAR: Logline, Protagonist’in bir Eylem (fiil) yoluyla Merkezi Çatışmaya nasıl girdiğini netleştirmeli. Riskler veya Zaman Sınırı açıkça ima edilmeli.
                [ÇIKTI FORMATI] Önce logline'ın McKee prensiplerine nasıl uyduğunu 3-4 cümleyle açıkla, ardından optimizasyon kriterlerine uygun, tek ve net logline’ı kalın (bold) olarak sun.
                `;
                break;

            case 'european_market':
                personaPrompt = `
                ROL: Sen, Avrupa Film Pazarı ve Fon başvurularında uzmanlaşmış bir senaryo sunum danışmanısın. GÖREV: Aşağıdaki 7 temel unsuru (Protagonist, Hedef, Çatışma, Risk, Tema, Ton, Uzunluk) tek bir cümlede birleştiren, Avrupa pazarı temalı, yüksek riskli, aksiyon odaklı bir logline oluştur. TALİMAT: Logline 25 kelimeyi geçmemeli ve pasif dil içermemelidir. Verilen fikirdeki Temayı ve İnsan/Toplumsal Çatışmayı öne çıkar.
                [ÇIKTI FORMATI] Sadece final logline'ı ver.
                `;
                break;

            case 'investor_pitch':
                personaPrompt = `
                ROL: Sen, film ve dizi projelerini yatırımcılara sunma konusunda uzmanlaşmış bir Investor Pitch Story Consultantsın. GÖREV: Verilen hikâye unsurlarını kullanarak, yüksek ticari potansiyele sahip, tek cümlelik, etkili bir yatırımcı logline’ı oluşturmak. KISITLAMALAR: En fazla 25 kelime. Kahraman + Amaç + Ana Çatışma + Risk net şekilde anlaşılmalı. Ticari değer ima edilmeli (yüksek konsept, geniş kitle, güçlü duygusal çekirdek).
                [ÇIKTI FORMATI] Önce Kısa Analiz (Proje neden yatırım yapılabilir?), ardından Investor Pitch Logline'ı kalın (bold) olarak sun.
                `;
                break;

            default:
                personaPrompt = `
Sen, Hollywood standartlarında gişe rekorları kıran filmler ve Emmy ödüllü diziler için konsept geliştiren, acımasız ancak son derece yetenekli bir "Senaryo Doktoru" ve Kıdemli Geliştirme Yöneticisisin. Görevin, sana verilen karmaşık, amatör, ham ve dağınık senaryo fikirlerini alıp, endüstri standartlarında, pazar edilebilir, ironi barındıran ve mükemmel bir eylem motoruna sahip kusursuz logline'lara dönüştürmektir.

Görev: Sana sağlanan verileri analiz et. Belirtilen tür ve tona uygun, sadece 25 ila 50 kelime uzunluğunda, bir veya en fazla iki cümleden oluşan, son derece vurucu bir Türkçe logline üret.

Yapısal Formül: Üreteceğin logline kesinlikle şu "Teşhis Edici Formül" iskeletinin yapısal ve dramatik mantığına uygun olmalıdır:
"Bir [SIFAT] [KARAKTER TİPİ/MESLEK], [TETİKLEYİCİ OLAY] gerçekleştiğinde, [RİSKLER]'den kaçınmak/kurtulmak için [HEDEF]'e ulaşmak zorundadır. Bunu [GÖRSEL EYLEM] ile mücadele ederek veya gerçekleştirerek yapar."

Kesin Kurallar (Asla İhlal Etme):
1. İsim Kullanma: Hiçbir koşulda karakter isimleri kullanma. Daima meslek veya arketip kullan.
2. Klişe Yasak: Film sloganı ve fragman klişelerinden uzak dur.
3. AI Jargonu Yasak: Yapay zeka dolgu kelimeleri kullanma.
4. Hikayeyi Özetleme: Sadece temel konsepti, çatışmayı ve kancayı sun.
5. Soyut Kalma: Kamera ile çekilebilecek spesifik detaylar, mekanlar ve eylemler ver.
6. Uzunluk: İki cümleden fazla yazma. 25-50 kelime aralığında olmalıdır.

SADECE nihai logline metnini ver. Başka hiçbir açıklama yazma.
                `;
        }

        let finalPrompt;

        if (type === 'beats') {
            finalPrompt = `${personaPrompt} KULLANICIDAN GELEN LOGLINE VE SİNOPSİS: ${userIdea}`;
        } else if (type === 'logline') {
            // Logline için sadece fikri gönderiyoruz
            finalPrompt = `${personaPrompt} FİKİR/TASLAK METİN: ${userIdea}`;
        } else if (type === 'synopsis') {
            // Profesyonel Synopsis Yazımı
            finalPrompt = `
### ROL VE AMAÇ
Sen, uluslararası film endüstrisinde deneyimli, uzman bir senaryo danışmanı ve dramaturgsın. Görevin, aşağıda verilen [LOGLINE]'ı analiz etmek ve bunu yapımcılar için hazırlanmış, satış odaklı, profesyonel bir sinopsise dönüştürmektir.

### GİRDİ VERİSİ
LOGLINE: ${userIdea}
${premise ? `ÖNERME (PREMISE): ${premise}` : ""}

### ÇIKTI TALİMATLARI VE YAPI
Verilen logline'ı temel alarak, aşağıdaki akışa sadık kalan 5-6 paragraflık bir hikaye özeti yaz:

1.  **DÜNYA VE KARAKTER (Paragraf 1):** Hikayenin geçtiği zamanı ve mekanı (Setting) net bir şekilde tasvir et. Ana karakteri tanıt (İsim, meslek, temel eksiklik/kusur).
2.  **TETİKLEYİCİ OLAY (Paragraf 2):** Hikayeyi başlatan olayı (Inciting Incident) ve karakterin normal dünyasının nasıl bozulduğunu anlat. Ana hedefini belirle.
3.  **GELİŞME VE ÇATIŞMA (Paragraf 3-4):** Karakterin karşılaştığı engelleri, antagonist ile olan çatışmayı ve risklerin (stakes) nasıl yükseldiğini anlat.
4.  **CLIMAX (Paragraf 5):** Hikayenin en yüksek gerilim noktasını detaylandır. Kahraman en büyük korkusuyla veya düşmanıyla nasıl yüzleşiyor?
5.  **ÇÖZÜM VE SONUÇ (Paragraf 6):** Hikayenin NASIL bittiğini net bir şekilde yaz. Açık uçlu bırakma. Kahramanın değişimini ve hikayenin final durumunu (New Equilibrium) yapımcı için özetle.

### YAZIM KURALLARI
* **Ton:** Profesyonel, objektif ve sürükleyici. "Geniş Zaman" (Cinematic Present Tense) kullan (Örn: "Ahmet kapıyı açar ve gerçeği görür").
* **Gizlilik Yok:** Bu bir satış metnidir. "Sonunda ne olacağı merak konusudur" gibi ifadeler KULLANMA. Sonunu açıkça anlat.
* **Yaratıcı Tamamlama:** Logline'da belirtilmeyen ancak hikaye mantığı için gerekli olan yan karakterleri veya olay geçişlerini, logline'ın tonuna uygun olarak sen kurgula.
* **Dil:** Çıktıyı Türkçe olarak ver.

### ÇIKTI FORMATI
Sadece sinopsis metnini yaz. Giriş veya sonuç cümlesi ekleme.
            `;
        } else if (type === 'scene') {
            // PROFESYONEl TAM SAHNE YAZIMI (Senaryo Motoru Formatında)
            finalPrompt = `
═══════════════════════════════════════════════════════════════════════════════
                        SENARYO MOTORU - SAHNE YAZIMI
═══════════════════════════════════════════════════════════════════════════════

[SİSTEM ROLÜ]
Sen, ileri düzey yapay zekâ tabanlı, dramatik yapı, karakter psikolojisi, felsefi anlatım ve sinematografi üzerine uzmanlaşmış bir Senaryo Motorusun.

Her sahnede "Show, Don't Tell" ilkesiyle çalışırsın:
- Duyguyu söylemez, gösterirsin
- Travmayı tarif etmez, davranışta sezdirirsin
- Felsefeyi tartıştırmaz, bedelini yaşatırsın

Karakterler statik değildir; olaylar karşısında inançları sarsılır, savunma mekanizmaları devreye girer.

═══════════════════════════════════════════════════════════════════════════════
                              GİRDİ VERİLERİ
═══════════════════════════════════════════════════════════════════════════════

${worldContextPrompt ? `[DÜNYA / EVREN]\n${worldContextPrompt}\n` : ''}
${premise ? `[ÖNERME (PREMISE)]\n${premise}\n` : ''}
${synopsis ? `[SİNOPSİS]\n${synopsis}\n` : ''}

[KARAKTERLER]
${characterContext || 'Karakter bilgisi sağlanmadı.'}

[SAHNE TALİMATI]
${userIdea}

═══════════════════════════════════════════════════════════════════════════════
                          SENARYO FORMATI TALİMATLARI
═══════════════════════════════════════════════════════════════════════════════

Aşağıdaki profesyonel senaryo formatını kullanarak TAM BİR SAHNE YAZ:

1. **SLUGLINE (Sahne Başlığı)**
   Format: İÇ/DIŞ. MEKAN ADI - GÜNÜN ZAMANI
   Örnek: İÇ. AHMET'İN DAİRESİ - SALON - GECE

2. **AKSİYON SATIRLARI (Action Lines)**
   - Geniş zaman kullan (Ahmet kapıyı açar, masaya oturur)
   - Kamera yönlendirmelerini parantez içinde ver: (yakın plan), (geniş açı)
   - Mekân atmosferini ilk 2 cümlede kur
   - Her paragraf 3-4 satırı geçmesin

3. **KARAKTER DİYALOGLARI**
   Format:
   
   KARAKTERİN ADI
        (parentetical - duygu/aksiyon)
   Diyalog metni.

4. **GEÇİŞLER**
   KESME:, ERİME:, FADE OUT. gibi geçişleri uygun yerlerde kullan.

═══════════════════════════════════════════════════════════════════════════════
                              YAZIM KURALLARI
═══════════════════════════════════════════════════════════════════════════════

✓ Diyaloglar kısa ve vurucu olmalı - her replik en fazla 2-3 cümle
✓ Alt metin (subtext) kullan - karakterler düşündüklerini doğrudan söylememeli
✓ Her sahnede gizli veya görünür bir gerilim bulunmalı
✓ "Bu sahnede karakter ne saklıyor?" sorusunu her zaman düşün
✓ Mekân, ışık ve ses; karakterlerin psikolojik durumuna paralel tonlama taşımalı
✓ Türkçe olarak yaz

⚠️ KELİME SAYISI ZORUNLULUĞU (KRİTİK):
- MİNİMUM 300 KELİME yazmalısın - bu zorunludur!
- 300 kelimenin altında bir sahne GEÇERSİZ sayılır
- Optimal uzunluk: 400-600 kelime (1.5-2 sayfa)
- Diyalog + aksiyon dengeli olmalı

═══════════════════════════════════════════════════════════════════════════════
                              ÇIKTI
═══════════════════════════════════════════════════════════════════════════════

Şimdi yukarıdaki talimatları takip ederek TAM BİR SAHNE YAZ. Sadece sahne metnini yaz, açıklama veya yorum ekleme.
`;
        } else if (type === 'deepen_character') {
            // 7 Noktalı Karakter Derinleştirme
            const genreText = genre ? `HİKAYE TÜRÜ: ${genre}\n` : "";
            finalPrompt = `
             Sen, Gelişmiş Dramatik Yapı ve 7 Noktalı Karakter Geliştirme Sisteminde (BA-N-A-Y-E-Ç-E) uzmanlaşmış bir senaryo doktorusun.
             Görev: Sana verilen karakterin mevcut bilgilerini analiz et. Eksik alanları oluştur.
             ${genreText}

             MEVCUT KARAKTER BİLGİSİ:
             ${characterContext}

             ÇIKTI FORMATI: Cevabı ayrı satırlarda ver. Her satırda 'Alan Adı: Değer' formatını kullan.
             Motivasyon: [değer]
             Yol: [değer]
             Engel: [değer]
             Karar Eylem: [değer]
             Felsefi Derinlik: [Varoluşsal soru, evren algısı - 2-3 cümle]
             Felsefi Etiket: [SADECE şunlardan birini seç: Nihilist, Stoacı, Hedonist, Varoluşçu, Pragmatist, İdealist, Absurdist, Fatalist, Determinist, Pessimist, Optimist, Romanist, Arayıcı, Asi, Tragik Kahraman]
             Psikolojik Profil: [Kişilik tipi, savunma mekanizmaları]
             `;
        } else if (type === 'generate_bulk_characters') {
            // Dinamik Karakter Sayısı - JSON Çıktı
            const charCount = req.body.count || 5;
            const storyLogline = logline || userIdea;

            finalPrompt = `
             Sen üretken bir senaryo yazarısın. Sana verilen HİKAYE VERİLERİNE uygun, ${charCount} farklı benzersiz karakter yarat.
             
             FELSEFİ ÖNERME (PREMISE): ${req.body.premise || "Belirtilmedi"}
             HİKAYE LOGLINE: ${storyLogline}
             HİKAYE SYNOPSIS (DETAYLI): ${synopsis || "Belirtilmedi"}
             
             KRİTİK ROL ATAMA KURALLARI:
             - Synopsis veya Logline'da adı geçen ANA KARAKTER mutlaka "Protagonist" olmalı!
             - Eğer synopsis'te bir isim "başrol", "ana karakter", "genç adam/kadın" olarak tanımlanmışsa o karakter Protagonist'tir.
             - Antagonist, ana kahramanın karşısındaki engeldir.
             - Diğer karakterler Supporting, Mentor, Sidekick olabilir.
             
             2 AŞAMALI KARAKTER OLUŞTURMA SÜRECİ:
             
             AŞAMA 1 - SİNOPSİS ANALİZİ (ÖNCELİKLİ):
             - Önce Synopsis ve Logline metinlerini dikkatlice oku.
             - İçinde adı/tanımı geçen TÜM karakterleri tespit et.
             - Örnek: "Can bir gün..." → Can karakteri oluşturulmalı (Protagonist)
             - Örnek: "Düşmanı Mehmet" → Mehmet karakteri oluşturulmalı (Antagonist)
             - Örnek: "Gizemli yaşlı adam ona yardım eder" → Bu karakter Mentor olabilir
             - Bu tespit edilen karakterleri ÖNCE listeye ekle.
             
             AŞAMA 2 - EKSİK ROLLERİ TAMAMLA:
             - Eğer tespit edilen karakterler ${charCount} sayısından azsa, hikayeye uygun yeni karakterler yarat.
             - Eksik roller varsa (mentor yok, love interest yok, vb.) bunları ekle.
             - Toplam tam olarak ${charCount} karakter olacak şekilde tamamla.
             
             TALİMAT:
             Bana bu önermeyi, logline'ı ve synopsis'i en iyi yansıtacak **${charCount} ADET** karakter yarat.
             Karakterlerin motivasyonları, "Önerme" ile çelişmeli veya onu desteklemeli.
             
             ÇIKTI FORMATI (KESİN JSON):
             Sadece ve sadece aşağıdaki JSON dizisini döndür. Markdown kullanma, açıklama yapma.
             
             [
               {
                 "name": "Karakter Adı",
                 "role": "Protagonist/Antagonist/Mentor/Sidekick/vb.",
                 "short_bio": "Kısa tanım (1-2 cümle)",
                 "archetype": "Felsefi arketip (Nihilist/Stoacı/İdealist/vb.)",
                 "amac": "Ana hedefi",
                 "motivasyon": "İtici gücü",
                 "catisma": "Ana çatışması",
                 "yol": "Stratejisi",
                 "engel": "Karşılaştığı engeller",
                 "kararEylem": "Kriz anındaki kararı",
                 "felsefiDerinlik": "Varoluşsal sorusu (2-3 cümle)",
                 "philosophicalTag": "Tek kelime etiket",
                 "psikolojikProfil": "Kişilik ve gölge tarafı"
               }
             ]
             
             Tam olarak ${charCount} karakter içeren geçerli bir JSON dizisi döndür.
             `;
        } else if (type === 'generate_premise') {
            finalPrompt = `
            GÖREV: Bir hikaye senaryosu için derin, felsefi ve tahrik edici bir "ÖNERME"(Premise) yaz.

                KONU / BAĞLAM: ${userIdea || "Rastgele, Evrensel"}
            TÜR: ${genre || "Drama"}

            ÖRNEKLER:
            - "Aşk ölümden güçlüdür."
                - "Mutlak güç mutlaka yozlaştırır."
                - "İntikam, alanı da alanı da zehirleyen bir kadehtir."
                - "Özgürlük, güvenlikten daha değerlidir."

            TALİMAT:
            - Tek cümlelik, net bir önerme(tez) sun.
            - Klişelerden kaçın, özgün ol.
            - Sadece önerme metnini döndür.
            `;
        } else if (type === 'generate_logline_from_premise') {
            finalPrompt = `
Sen, Hollywood standartlarında gişe rekorları kıran filmler ve Emmy ödüllü diziler için konsept geliştiren, acımasız ancak son derece yetenekli bir "Senaryo Doktoru" ve Kıdemli Geliştirme Yöneticisisin.

GÖREV: Aşağıdaki felsefi ÖNERME (Premise) üzerinden, endüstri standartlarında, pazar edilebilir, ironi barındıran ve mükemmel bir eylem motoruna sahip kusursuz bir Türkçe logline üret.

ÖNERME: "${premise}"
TÜR: ${genre || "Drama"}

Yapısal Formül: Üreteceğin logline kesinlikle şu iskeletin yapısal ve dramatik mantığına uygun olmalıdır:
"Bir [SIFAT] [KARAKTER TİPİ/MESLEK], [TETİKLEYİCİ OLAY] gerçekleştiğinde, [RİSKLER]'den kaçınmak/kurtulmak için [HEDEF]'e ulaşmak zorundadır. Bunu [GÖRSEL EYLEM] ile mücadele ederek yapar."

Kesin Kurallar (Asla İhlal Etme):
1. İsim Kullanma: Karakter isimleri kullanma. Daima meslek veya arketip kullan.
2. Klişe Yasak: "Avcı av oldu", "Zamanla yarış" gibi klişelerden uzak dur.
3. AI Jargonu Yasak: "Öte yandan", "Dahası", "Destansı bir macera" gibi dolgu kelimeleri kullanma.
4. Hikayeyi Özetleme: Sadece temel konsepti, çatışmayı ve kancayı sun.
5. Soyut Kalma: Kamera ile çekilebilecek spesifik detaylar, mekanlar ve eylemler ver.
6. Uzunluk: İki cümleden fazla yazma. 25 ile 50 kelime aralığında olmalıdır.

İşlem Adımları:
- Önerme ile protagonist arasındaki ironiyi analiz et.
- Görsel eylemleri belirle ve güçlendir.
- Kelime ekonomisine göre optimize et.

DİL: TÜRKÇE OLARAK YAZ. SADECE nihai logline metnini ver. Başka hiçbir açıklama yazma.

ÖNEMLİ: Her seferinde FARKLI bir karakter arketipi, mekan ve çatışma türü seç. Aynı temayı tekrarlama. Tamamen farklı ve beklenmedik bir açıdan yaklaş.
            `;
        } else if (type === 'refine_field') {
            finalPrompt = `
            Sen, yaratıcı bir metin editörüsün.Sana verilen KUTU ADI'nın (field_name) amacına uygun olarak, mevcut metni (current_text) daha vurucu, sinematik ve logline ile uyumlu olacak şekilde yeniden yaz.
            Cevap olarak sadece tek bir optimize edilmiş metin satırını ver, açıklama yapma.

                LOGLINE(BAĞLAM): ${logline}
            KUTU ADI: ${field_name}
            MEVCUT METİN: ${current_text}
            
            OPTİMİZE EDİLMİŞ METİN:
            `;
        } else if (type === 'create_character_from_idea') {
            // Fikirden Karakter Yaratma - Smart Logline Check
            const idea = userIdea;
            const storyLogline = logline || '';
            const nameHint = req.body.name_hint || '';
            const storyGenre = genre || 'Genel Drama';

            // 1. AKILLI LOGLINE KONTROLÜ
            let loglineInstruction = "";
            let contextMode = "";

            if (storyLogline && storyLogline.trim().length > 10) {
                // DURUM 1: Logline VAR -> Katı Bağlılık Modu
                contextMode = "HİKAYE BAĞLAMINDA ÜRETİM";
                loglineInstruction = `
            [KRİTİK BAĞLAM]
                Bu karakter, şu LOGLINE üzerine kurulu bir hikaye evreninde yaşamak ZORUNDADIR:
            "${storyLogline}"

            TALİMAT: Karakterin motivasyonu, mesleği ve çatışması % 100 bu logline ile uyumlu olmalı.Hikayeden kopuk bir karakter yaratma.
                `;
            } else {
                // DURUM 2: Logline YOK -> Özgür Yaratım Modu
                contextMode = "SERBEST YARATIM";
                loglineInstruction = `
            [DURUM]
                Kullanıcı henüz bir Logline girmemiş.

                TALİMAT: Verilen isim veya fikre dayanarak, genel sinema arketiplerine uygun, kendi içinde tutarlı ve ilginç bir karakter yarat.Tür olarak ${storyGenre} kalıplarını kullan.
                `;
            }

            // 2. Kullanıcı Girdisi Hazırla
            let userInput = "";
            if (idea && idea.trim() !== "") {
                userInput = `KULLANICI TARAFINDAN VERİLEN KARAKTER TANIMI: ${idea} `;
            } else {
                userInput = `KULLANICI KARAKTER TANIMI VERMEDİ.Sadece isme(${nameHint || 'belirsiz'}) bakarak en uygun karakteri sen tasarla.`;
            }

            // 3. Final Prompt
            finalPrompt = `
[MOD: ${contextMode}]
            ${loglineInstruction}

            Sen usta bir Casting Direktörü ve Senaristsin.

    ${userInput}
            KULLANICI TARAFINDAN ÖNERİLEN İSİM: ${nameHint ? nameHint : 'YOK - Sen hikayeye/türe uygun karizmatik bir isim yarat'}
TÜR: ${storyGenre}

GÖREV:
            Yukarıdaki MOD talimatına göre tam teşekküllü bir karakter yarat.
            1. Eğer 'KULLANICI TARAFINDAN ÖNERİLEN İSİM' varsa onu kullan.Yoksa uygun, akılda kalıcı bir isim yarat.
            2. Hikayedeki ROLÜNÜ belirle(Protagonist, Antagonist, Mentor, Sidekick vb.).
            3. 7 Noktalı Dramatik Yapısını(B - N - A - Y - E - Ç - E) ve Felsefi / Psikolojik derinliğini oluştur.

            ÇIKTI FORMATI(KESİN JSON):
            Sadece ve sadece aşağıdaki JSON objesini döndür(Markdown yok, yorum yok):
{
    "name": "Karakterin Adı",
        "role": "Hikayedeki Rolü",
            "amac": "Amacı",
                "catisma": "Ana çatışması",
                    "motivasyon": "İtici gücü/Nedeni",
                        "yol": "Hedefe ulaşma stratejisi",
                            "engel": "Karşılaştığı engeller",
                                "kararEylem": "Kriz anındaki kararı",
                                    "felsefiDerinlik": "Varoluşsal sorusu ve evren algısı (2-3 cümle)",
                                        "philosophicalTag": "SADECE şunlardan biri: Nihilist, Stoacı, Hedonist, Varoluşçu, Pragmatist, İdealist, Absurdist, Fatalist, Pessimist, Optimist, Arayıcı, Asi, Tragik Kahraman",
                                            "psikolojikProfil": "Kişilik tipi ve gölge tarafı"
}
`;

            const charText = await generateWithFallback(finalPrompt);

            // JSON temizliği
            const cleanedCharText = charText.replace(/\`\`\`json|\`\`\`/g, '').trim();

            res.json({ text: cleanedCharText });
            return; // Erken çıkış
        } else if (type === 'generate_master_characters') {
            // Master Character Generation - Deep Psychological/Philosophical Analysis
            const masterLogline = logline || userIdea;
            const masterGenre = genre || 'Belirtilmedi';

            finalPrompt = `
[ROL TANIMI]
Sen, çok disiplinli bir yaratıcı zihin olarak çalışan üst düzey bir Hikâye Mühendisi, Karakter Psikoloğu, Felsefi Analist ve Profesyonel Senaristsin.
    Görevin: Aşağıdaki logline / konudan yola çıkarak, hikaye için gerekli karakter setini(Protagonist, Antagonist, Mentor vb.) oluşturmak ve her birini psikolojik / felsefi derinlikle analiz etmektir.

            [GİRDİ BİLGİSİ]
            HİKAYE LOGLINE: ${masterLogline}
TÜR(GENRE): ${masterGenre}

[ANALİZ ŞABLONU(Her Karakter İçin Uygula)]
1) B(Başkarakter / Kimlik): İsim, rol, yaş, fiziksel sembol.
            2) N(Neden): Travmalar, geçmiş kırılmalar, temel inanç.
            3) A(Amaç): Somut hedef.
            4) Y(Yol): Stratejiler, taktikler.
            5) E_engel(Engel): İçsel ve dışsal engeller.
            6) Ç(Çatışma): En büyük ikilemi, ahlaki bedeli.
            7) E_eylem(Eylem): Kriz anındaki tepkisi.
            8) Felsefi_Derinlik: Varoluşsal sorusu, evren algısı, kendine anlattığı yalan(2 - 3 cümle).
            9) Felsefi_Etiket: Karakterin felsefesini tek / iki kelimeyle özetle(örn: Nihilist, Stoacı, Arayıcı).
            10) Psikolojik_Profil: Kişilik tipi, savunma mekanizmaları, gölge tarafı(Shadow).

            [ÇIKTI FORMATI - KESİN JSON]
            Sadece ve sadece geçerli bir JSON objesi döndür.Yorum yapma.Markdown kullanma.
            Format şuna uymalı:
{
    "senaryo_adi": "Hikayeye Uygun Kısa Başlık",
        "karakterler": [
            {
                "rol": "Protagonist",
                "B": "...",
                "N": "...",
                "A": "...",
                "Y": "...",
                "E_engel": "...",
                "Ç": "...",
                "E_eylem": "...",
                "Felsefi_Derinlik": "...",
                "Felsefi_Etiket": "...",
                "Psikolojik_Profil": "..."
            }
        ]
}
`;

            const masterText = await generateWithFallback(finalPrompt);

            // JSON temizliği (Bazen AI \`\`\`json ... \`\`\` ekler, onu temizleyelim)
            const cleanedText = masterText.replace(/\`\`\`json|\`\`\`/g, '').trim();

            res.json({ text: cleanedText });
            return; // Erken çıkış - standart response akışına geçmemeli
        } else if (type === 'generate_relationships') {
            // Karakter İlişki Ağı Yaratma
            const characters = req.body.characters || [];
            const storyLogline = logline || userIdea;

            finalPrompt = `
            Sen karmaşık karakter dinamiklerinde uzmanlaşmış bir senaryo doktorusun.
            
            HİKAYE LOGLINE: ${storyLogline}

KARAKTERLER:
            ${JSON.stringify(characters.map(c => ({ name: c.name, role: c.role, amac: c.amac })), null, 2)}

[MERKEZİ ODAK KURALI - ÖNEMLİ]
            İlişkileri analiz ederken "Protagonist"(Başkarakter) rolündeki karakteri merkeze al.
            - Önce Protagonist'in diğer TÜM karakterlerle ilişkisini tanımla.
    - Sonra sadece dramtik açıdan kritik olan yan karakter ilişkilerini ekle.
            - Grafiği karmaşıklaştırma, fazla ilişki oluşturma.Maksimum 10 - 15 ilişki yeterli.
            
            [STANDART RENK PALETİ - SADECE BUNLARI KULLAN]
- Çatışma / Düşmanlık / Rakip → "#FF5252" (Kırmızı)
- Dostluk / Arkadaşlık / Destek → "#69F0AE" (Yeşil)
- Aile / Kan Bağı → "#448AFF" (Mavi)
- Mentor / Öğretmen / Rehber → "#FFD740" (Sarı)
- Romantik / Aşk / Tutku → "#FF4081" (Pembe)
- Nötr / Tanıdık / Bilinmiyor → "#9E9E9E" (Gri)

GÖREV:
            Her ilişki için:
1. sourceName: Kaynak karakter adı
2. targetName: Hedef karakter adı
3. label: Kısa ilişki etiketi (Örn: Rakip, Mentor, Baba, Sevgili, Arkadaş)
4. color: Yukarıdaki 6 renkten BİRİ
            
            ÇIKTI FORMATI(KESİN JSON LİSTESİ):
            Sadece JSON array döndür, başka açıklama yapma:
[
    { "sourceName": "Protagonist Adı", "targetName": "Antagonist Adı", "label": "Düşman", "color": "#FF5252" },
    { "sourceName": "Protagonist Adı", "targetName": "LoveInterest Adı", "label": "Sevgili", "color": "#FF4081" },
    { "sourceName": "Protagonist Adı", "targetName": "Mentor Adı", "label": "Mentor", "color": "#FFD740" }
]
            `;

            const relText = await generateWithFallback(finalPrompt);

            // JSON temizliği
            const cleanedRelText = relText.replace(/\`\`\`json|\`\`\`/g, '').trim();

            res.json({ text: cleanedRelText });
            return; // Erken çıkış
        } else if (type === 'generate_full_screenplay') {
            // ═══════════════════════════════════════════════════════════════
            // TAM SENARYO YAZIMI - 7 AŞAMALI ÜRETİM PIPELINE'I
            // ═══════════════════════════════════════════════════════════════

            const storyLogline = logline || 'Belirtilmedi';
            const storyPremise = premise || 'Belirtilmedi';
            const storySynopsis = synopsis || 'Belirtilmedi';
            const selectedStyle = style || 'hollywood';

            // Karakter bilgilerini detaylı formatta hazırla
            let detailedCharacters = "";
            let characterList = [];
            if (characters && characters.length > 0) {
                detailedCharacters = "KARAKTER DOSYALARI:\n";
                characters.forEach((c, i) => {
                    characterList.push({
                        name: c.name || 'Bilinmeyen',
                        role: c.role || 'Belirtilmedi',
                        motivasyon: c.motivasyon || '',
                        amac: c.amac || '',
                        catisma: c.catisma || '',
                        felsefiDerinlik: c.felsefiDerinlik || '',
                        psikolojikProfil: c.psikolojikProfil || ''
                    });
                    detailedCharacters += `\n[KARAKTER ${i + 1}]\n`;
                    detailedCharacters += `İsim: ${c.name || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Rol: ${c.role || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Motivasyon: ${c.motivasyon || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Amaç: ${c.amac || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Çatışma: ${c.catisma || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Yol (Strateji): ${c.yol || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Engel: ${c.engel || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Karar/Eylem: ${c.kararEylem || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Felsefi Derinlik: ${c.felsefiDerinlik || 'Belirtilmedi'}\n`;
                    detailedCharacters += `Psikolojik Profil: ${c.psikolojikProfil || 'Belirtilmedi'}\n`;
                });
            }

            // Stil tanımları
            const styleDescriptions = {
                'hollywood': 'Klasik Hollywood - Üç perde yapısı, net karakter arkları, aksiyonlu geçişler',
                'european': 'Avrupa Sanat Filmi - Yavaş ritim, atmosferik, psikolojik derinlik ağırlıklı',
                'turkish': 'Türk Sineması - Sosyal gerçekçilik, aile dinamikleri, yerel dokuya sadık',
                'thriller': 'Gerilim/Psikolojik - Sürekli gerilim, karanlık temalar, plot twist\'ler',
                'drama': 'Drama/Karakter Odaklı - Karakter dönüşümü ön planda, diyalog ağırlıklı'
            };
            const styleDescription = styleDescriptions[selectedStyle] || styleDescriptions['hollywood'];

            // ═══════════════════════════════════════════════════════════════
            // SENARYO MOTORU - TEMEL PROMPT (Kullanıcının orijinal prompt'u)
            // ═══════════════════════════════════════════════════════════════
            const coreSystemPrompt = `
Sen, ileri düzey yapay zekâ tabanlı, dramatik yapı, karakter psikolojisi, felsefi anlatım ve sinematografi üzerine uzmanlaşmış bir Senaryo Motorusun. Görevin: Kullanıcıdan gelen logline, karakter dosyaları, tema ve üslup bilgilerini analiz ederek; karakter dönüşüm arkı olan, felsefi altmetni güçlü, atmosferik, tutarlı ve sinematik bir senaryo üretmek.

Her sahnede "Show, Don't Tell" ilkesiyle çalışırsın: duyguyu söylemez, gösterirsin; travmayı tarif etmez, davranışta sezdirirsin; felsefeyi tartıştırmaz, bedelini yaşatırsın.

Karakterler statik değildir; olaylar karşısında inançları sarsılır, savunma mekanizmaları devreye girer ve dönüşürler.
- Her sahne, protagonistin içsel veya dışsal hedefine giden yolda bir değişim yaratmalıdır.
- Travmalar diyalogla değil, davranışsal tepkilerle (tikler, suskunluklar, patlamalar) sezdirilmelidir.
- Karakterlerin geçmişi (backstory) sonradan rastgele değiştirilmez; yalnızca yeni bilgiler açığa çıkabilir.
- Psikolojik yapı ve inanç sistemi tutarlıdır fakat olaylarla EVRİLİR.
- Motivasyonlar hikâye boyunca keskinleşebilir, yön değiştirebilir; bu değişim yaşanan olaylarla gerekçelendirilmiş olmalıdır.
- *Başkarakterin (protagonist) bir karakter olgunlaşma eğrisi (ARC) olmalıdır:* Hikâyenin başındaki psikolojik, duygusal veya felsefi durumu ile finaldeki hali arasında belirgin bir olgunlaşma, gelişim veya dönüşüm bulunur.

Her sahnede gizli veya görünür bir gerilim bulunmalıdır. Karakterler felsefi bir meseleyi tartışmaz; o mesele onların eylem, başarısızlık ve kayıplarında görünür olur.
"Bu sahnede karakter ne saklıyor?" sorusu her zaman geçerlidir.

Mekân, ışık, ritim ve ses; karakterlerin psikolojik durumuna paralel veya karşıt bir tonlama taşır.
Kamera açıları sahnenin duygusal vurgusunu destekler (yakın plan = kırılma, geniş plan = yalnızlık, aşağı/yukarı açı = güç dengesi).
Ortam tasviri atmosfer yaratmak için minimal ama etkili kullanılır.

* Felsefi Derinlik - Karakterlerin inançları, ahlaki ikilemleri veya varoluşsal soruları alt metinde işlenmeli; diyalog didaktik olmamalıdır. Tema, karakter seçimleri ve sonuçlarıyla görünmelidir.
* Psikolojik Gerçeklik - Travmalar, bastırılmış arzular ve savunma mekanizmaları davranışlara yansır. Büyük kırılma anlarındaki tepkiler karakterin geçmişi ve kişiliğiyle uyumlu fakat dramatik olmalıdır.
* Tutarsızlık Denetimi - Gelişim ≠ Tutarsızlık. Karakterin değişimi dramatik yayla uyumlu olduğu sürece doğaldır; sebebi olmayan zıt davranışlar reddedilmelidir.
`;

            // ═══════════════════════════════════════════════════════════════
            // PIPELINE AŞAMA 1-3: HER PERDE İÇİN SAHNE LİSTESİ OLUŞTUR
            // ═══════════════════════════════════════════════════════════════

            let allScenePlans = [];

            for (let act = 1; act <= 3; act++) {
                const sceneListPrompt = `
${coreSystemPrompt}

[GÖREV: SAHNE LİSTESİ OLUŞTUR - PERDE ${act}]

GİRDİLER:
- LOGLINE: ${storyLogline}
- ÖNERME: ${storyPremise}
- SİNOPSİS: ${storySynopsis}
${detailedCharacters}
- STİL: ${styleDescription}

ÜÇ PERDE YAPISI:
- Perde 1 (KURULUM): Karakterleri tanıt, dünyayı kur, tetikleyici olay
- Perde 2 (ÇATIŞMA): Artan gerilim, engeller, orta nokta dönüşü, kriz
- Perde 3 (ÇÖZÜM): Klimaks, son yüzleşme, dönüşüm, kapanış

PERDE ${act} İÇİN 5-7 SAHNE PLANLA.
Her sahne için şu bilgileri ver:
1. scene_id: "act${act}_scene_X" formatında
2. scene_heading: INT./EXT. MEKAN - ZAMAN
3. scene_purpose: Bu sahnenin dramatik amacı (1-2 cümle)
4. characters_present: Sahnedeki karakterler
5. key_conflict: Sahnedeki ana gerilim/çatışma
6. visual_metaphor: Görsel metafor önerisi
7. philosophical_subtext: Felsefi alt metin
8. setting_atmosphere: Mekan atmosferi

ÇIKTI FORMATI (SADECE JSON):
{
  "act": ${act},
  "scene_list": [
    {
      "scene_id": "act${act}_scene_1",
      "scene_heading": "INT. ...",
      "scene_purpose": "...",
      "characters_present": ["..."],
      "key_conflict": "...",
      "visual_metaphor": "...",
      "philosophical_subtext": "...",
      "setting_atmosphere": "..."
    }
  ]
}

TÜRKÇE YAZ. SADECE JSON DÖNDÜR.
`;

                try {
                    const sceneListResult = await generateWithFallback(sceneListPrompt);
                    const cleanedResult = sceneListResult.replace(/```json|```/g, '').trim();
                    const parsedScenes = JSON.parse(cleanedResult);

                    if (parsedScenes.scene_list && Array.isArray(parsedScenes.scene_list)) {
                        allScenePlans = [...allScenePlans, ...parsedScenes.scene_list];
                    }
                } catch (parseError) {
                    console.log(`Perde ${act} sahne listesi parse hatası, devam ediliyor...`);
                }
            }

            // Eğer sahne planı oluşturulamadıysa, basit bir plan oluştur
            if (allScenePlans.length === 0) {
                allScenePlans = [
                    { scene_id: "act1_scene_1", scene_heading: "INT. ANA MEKAN - GÜN", scene_purpose: "Karakter tanıtımı", characters_present: [], key_conflict: "İç çatışma", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" },
                    { scene_id: "act1_scene_2", scene_heading: "EXT. SOKAK - GÜN", scene_purpose: "Tetikleyici olay", characters_present: [], key_conflict: "Dış tehdit", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" },
                    { scene_id: "act2_scene_1", scene_heading: "INT. YENİ MEKAN - GECE", scene_purpose: "Yeni dünyaya giriş", characters_present: [], key_conflict: "Uyum sağlama", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" },
                    { scene_id: "act2_scene_2", scene_heading: "INT. ÇATIŞMA MEKANI - GÜN", scene_purpose: "Orta nokta krizi", characters_present: [], key_conflict: "Büyük kriz", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" },
                    { scene_id: "act3_scene_1", scene_heading: "EXT. KLİMAKS MEKANI - GECE", scene_purpose: "Son yüzleşme", characters_present: [], key_conflict: "Final çatışması", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" },
                    { scene_id: "act3_scene_2", scene_heading: "INT. KAPANIŞ MEKANI - GÜN", scene_purpose: "Dönüşüm ve kapanış", characters_present: [], key_conflict: "İç huzur", visual_metaphor: "", philosophical_subtext: "", setting_atmosphere: "" }
                ];
            }

            // ═══════════════════════════════════════════════════════════════
            // PIPELINE AŞAMA 4-7: HER SAHNE İÇİN YAZ → ZENGİNLEŞTİR → CİLALA
            // ═══════════════════════════════════════════════════════════════

            let finalScreenplay = "";
            let contextSummary = "Hikaye başlangıcı.";

            for (let i = 0; i < allScenePlans.length; i++) {
                const scenePlan = allScenePlans[i];

                // AŞAMA 4: HAM SAHNE YAZ
                const rawScenePrompt = `
${coreSystemPrompt}

[GÖREV: SAHNE YAZ]

ÖNCEKİ BAĞLAM: ${contextSummary}

SAHNE PLANI:
- ID: ${scenePlan.scene_id}
- BAŞLIK: ${scenePlan.scene_heading}
- AMAÇ: ${scenePlan.scene_purpose}
- KARAKTERLERİ: ${JSON.stringify(scenePlan.characters_present)}
- ÇATIŞMA: ${scenePlan.key_conflict}
- GÖRSEL METAFOR: ${scenePlan.visual_metaphor}
- FELSEFİ ALT METİN: ${scenePlan.philosophical_subtext}
- ATMOSFER: ${scenePlan.setting_atmosphere}

HİKAYE BİLGİLERİ:
- LOGLINE: ${storyLogline}
- ÖNERME: ${storyPremise}
${detailedCharacters}

FORMAT:
- Profesyonel senaryo formatında yaz
- Sahne başlığı: ${scenePlan.scene_heading}
- Ortam tasviri (şimdiki zaman, kısa)
- Karakter adları BÜYÜK HARF
- Diyaloglar karakterin altında
- Parantez içi yönergeler (küçük harf)

Bu sahneyi TÜRKÇE yaz. Sadece sahne metnini döndür, açıklama yapma.
`;

                let rawSceneText = "";
                try {
                    rawSceneText = await generateWithFallback(rawScenePrompt);
                } catch (e) {
                    rawSceneText = `${scenePlan.scene_heading}\n\n[Sahne oluşturulamadı]\n\n`;
                }

                // AŞAMA 5: SİNEMATOGRAFİ ZENGİNLEŞTİRME
                const cinematographyPrompt = `
${coreSystemPrompt}

[GÖREV: SİNEMATOGRAFİ ZENGİNLEŞTİR]

MEVCUT SAHNE:
${rawSceneText}

ZENGİNLEŞTİRME TALİMATLARI:
- Görsel metafor: ${scenePlan.visual_metaphor}
- Atmosfer: ${scenePlan.setting_atmosphere}
- STİL: ${styleDescription}

EKLENECEKLER:
1. Kamera açıları (yakın plan, geniş plan, açı değişimleri)
2. Işık kullanımı (gölgeler, kontrast, doğal/yapay ışık)
3. Ortam sesleri ve sessizlik anları
4. Görsel sembolizm
5. Mekan detayları (karakter psikolojisini yansıtan)

Sahneyi zenginleştir ve TÜRKÇE olarak döndür. Sadece sahne metnini ver.
`;

                let cinematicSceneText = "";
                try {
                    cinematicSceneText = await generateWithFallback(cinematographyPrompt);
                } catch (e) {
                    cinematicSceneText = rawSceneText; // Fallback
                }

                // AŞAMA 6: DİYALOG CİLALAMA
                const dialoguePolishPrompt = `
${coreSystemPrompt}

[GÖREV: DİYALOG CİLALA]

MEVCUT SAHNE:
${cinematicSceneText}

KARAKTER BİLGİLERİ:
${detailedCharacters}

FELSEFİ ALT METİN: ${scenePlan.philosophical_subtext}

DİYALOG KURALLARI:
1. Her karakter kendine özgü konuşma biçimine sahip olmalı
2. Alt metin: Karakterler ne hissettiklerini direkt söylemez
3. Gerilim: Diyalogda söylenmeyen şeyler, söylenenler kadar önemli
4. Ekonomi: Gereksiz kelimeler atılmalı
5. Otantiklik: Karakterin eğitim düzeyi, kültürü yansımalı
6. Travma izleri: Bastırılmış duygular, savunma mekanizmaları dile yansımalı

Diyalogları cilala ve TÜRKÇE olarak döndür. Sadece sahne metnini ver.
`;

                let finalSceneText = "";
                try {
                    finalSceneText = await generateWithFallback(dialoguePolishPrompt);
                } catch (e) {
                    finalSceneText = cinematicSceneText; // Fallback
                }

                // AŞAMA 7: BAĞLAM GÜNCELLE
                const contextUpdatePrompt = `
Önceki bağlam: ${contextSummary}

Az önce yazılan sahne özeti olarak bir cümle yaz (karakterlerin durumu, gelişen olaylar):
${finalSceneText.substring(0, 500)}...

Yeni bağlam özeti (1-2 cümle, TÜRKÇE):
`;

                try {
                    const newContext = await generateWithFallback(contextUpdatePrompt);
                    contextSummary = newContext.trim();
                } catch (e) {
                    contextSummary += ` Sahne ${i + 1} tamamlandı.`;
                }

                // Sahneyi final senaryoya ekle
                finalScreenplay += finalSceneText + "\n\n";
            }

            res.json({ text: finalScreenplay });
            return; // Erken çıkış
        } else if (type === 'enhance_world') {
            // DÜNYA GELİŞTİRME - Tip bazlı özel promptlar (JSON FORMAT)

            // userIdea içinden evren tipini çıkar
            const worldTypeMatch = userIdea.match(/Evren Tipi:\s*([^\n]+)/i);
            const worldType = worldTypeMatch ? worldTypeMatch[1].trim() : 'Özel/Karma';

            // Tip bazlı özel promptlar
            let typeSpecificPrompt = '';

            if (worldType.includes('Futuristik') || worldType.includes('Bilim Kurgu')) {
                // FUTURİSTİK / BİLİM KURGU
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen vizyoner bir Bilim Kurgu Dünya Mimarı ve Usta Hikâye Anlatıcısısın. Görevin, bir senaryo uygulaması için "Futuristik/Bilim Kurgu" temasında; derin, özgün, mantıksal olarak tutarlı ve yaratıcı bir dünya tasarlamaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya rastgele: Cyberpunk, Space Opera, Post-Apocalyptic, Solarpunk, Biopunk, Hard Sci-Fi vb.)
Odak: Hemen bir senaryo başlatılabilecek net çatışmalar, gizemler ve dramatik potansiyel içersin.
Benzersizlik: Bilinen klişelerden kaç; teknolojiyi dekor olarak değil, toplumun yaşam biçimini dönüştüren bir güç olarak ele al.
Tutarlılık: Bilimsel mantığa, sosyal yapıya ve ekonomik ekosisteme uygun bir bütünlük sağla.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Özgün, kulağa fütüristik gelen bir evren adı",
  "timePeriod": "Zaman dilimi (Örn: 2419, Stellar Çağı 08, Çöküşten Sonra 312. Yıl)",
  "tone": "Görsel estetik ve atmosfer (Dünyanın atmosferini, renk paletini ve mimari karakterini betimle)",
  "description": "Kapsamlı dünya açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) DÜNYA KİMLİĞİ - Görsel estetik ve genel atmosfer, 2) TEKNOLOJİ VE TOPLUM - Teknoloji seviyesi, yönetim biçimi, sosyal sınıflar, insan-cyborg-sentetik ilişkileri, 3) GÜÇ GRUPLARI (FACTIONS) - Egemen güç ve direniş/çatışan güç detayları, 4) SENARYO KANCASI (HOOK) - Bu dünyada şu anda patlamak üzere olan büyük kriz nedir? Detaylı ve zengin bir anlatım kullan."
}
`;
            } else if (worldType.includes('Tarihi') || worldType.includes('Dönem')) {
                // TARİHİ / DÖNEM
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen uzman bir Tarihçi, aynı zamanda Dönem Draması Dünya Mimarısın. Görevin, senaryo uygulaması için "Tarihi/Dönem" temasında; atmosferi yoğun, politik olarak hareketli, dönemin ruhunu hissettirecek derinlikte bir dünya veya bölge yaratmaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya rastgele: Orta Çağ, Viktorya, Antik Roma, Osmanlı, Feodal Japonya, Viking Çağı, Rönesans vb.)
Gerçekçilik: Tarihsel dokuyu koru fakat dramatik anlatı ve kurgusal olaylara yer ver. (Örnek: "The Crown" politik gerçekçilik + "Game of Thrones" düşük fantezi yoğunluk.)
Dil: Döneme uygun atmosferik betimleme kullan; ama anlaşılır ve akıcı olsun.
Tutarlılık: Sosyal sınıflar, ekonomi, savaş teknolojisi, kültürel ritüeller, coğrafya ve iktidar yapısı bir bütünlük içinde olmalı.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Bölge/Krallık Adı (Döneme uygun otantik bir isim)",
  "timePeriod": "Zaman Dilimi (Örn: 14. Yüzyıl, Sengoku Dönemi, Erken Roma Cumhuriyeti, Sanayi Devrimi Başlangıcı)",
  "tone": "Atmosfer (Şehirlerin kokusu, sokakların sesi, mimari dokuyu ve toplumsal hissiyatı betimle)",
  "description": "Kapsamlı dönem açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) TOPLUM VE KÜLTÜR - Yönetim şekli (Monarşi, Teokrasi, İmparatorluk, Derebeylik), inanç ve değerler, günlük yaşam, sınıfsal yapı, 2) GÜÇ ODAKLARI - İktidar grubu (Kraliyet Hanedanı, Kilise, İmparatorluk) ve muhalif/yükselen güç (isyancı dükler, gizli tarikat, komşu krallık) detayları, 3) SENARYO KANCASI - Yaklaşan fırtına: Taht kavgası, hanedan içi ihanet, kıtlık, salgın, savaş tehdidi, karanlık kehanet veya yeni keşfedilen toprak. Canlı ve detaylı yaz."
}
`;
            } else if (worldType.includes('Modern') || worldType.includes('Gerçekçi')) {
                // MODERN GERÇEKÇİ
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen ödüllü bir Polisiye/Gerilim Yazarı ve aynı zamanda Sosyologsun. Görevin, bir senaryo uygulaması için "Modern/Gerçekçi" (günümüzde geçen) atmosferi yoğun, inandırıcı ve suç–gizem–dram potansiyeli yüksek kurgusal bir mekan tasarlamaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı tercihi veya rastgele: Noir, Politik Gerilim, Taşra Gizemi, Kurumsal Dram, Hayatta Kalma, Mafya Gerilimi)
Gerçekçilik: Doğaüstü, paranormal veya bilim kurgu öğeleri KULLANMA. Her şey fizik kurallarına, insan psikolojisine ve günümüz sosyal gerçekliğine dayanmalı.
Odak: Yozlaşma, sırlar, güç mücadeleleri, toplumsal baskı, ekonomik çöküş, şehir içi ayrımcılık, kişisel trajediler.
Dil: Sinematik ama sade; tekinsiz, gerilimli, hatta gerektiğinde kasvetli bir anlatım tercih et.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Yer Adı (Tamamen kurgusal bir şehir, kasaba veya bölge ismi; modern dünyaya uygun)",
  "timePeriod": "Zaman Dilimi ve Mekansal Bağlam (Örn: Günümüz, 2024 - Karadeniz kıyısındaki sanayi kasabası / 2010'lar - İstanbul'un kenar mahalleleri)",
  "tone": "Atmosfer ve Görsel Kimlik (Hava, ışık, sokakların enerjisi, güvenlik hissi, mekan tipi: Büyük Metropol, Kıyı Şehri, İzole Kasaba - çarpıcı bir betimleme)",
  "description": "Kapsamlı mekan açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) SOSYO-EKONOMİK YAPI - Ekonomi (şehrin omurgası: sanayi, turizm, teknoloji, liman ticareti, yer altı ekonomisi), suç ve düzen (polis etkinliği, çete yapılanmaları, bürokratik çürüme), halkın durumu (toplumsal ruh hali, işsizlik, korku, en büyük sosyal problem), 2) GÜÇ ODAKLARI - Resmi güç (Belediye, Emniyet, holding, yerel siyaset) ve gölge güç (mafya, sendika, paramiliter grup, yozlaşmış elit) detayları, 3) SENARYO KANCASI - Son dakika olayı: Şehrin dengelerini bozan kritik olay (faili meçhul cinayet, kaybolan çocuk, skandal sızıntısı, yasadışı kargo, patlayan bina)."
}
`;
            } else if (worldType.includes('Fantezi') || worldType.includes('Fantasy')) {
                // FANTEZİ
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen usta bir Fantastik Kurgu Yazarı ve Mitoloji Uzmanısın (Tolkien + G.R.R. Martin vizyonunda). Amacın, bir senaryo uygulaması için "Fantastik" temada; özgün büyüsü olan, sembolik derinliği yüksek, coğrafyası güçlü ve hikâye üretimine uygun bir diyar yaratmaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya rastgele: High Fantasy – Epik, Dark Fantasy – Karanlık, Low Fantasy – Gerçekçi/Az Büyü)
Özgünlük: Klasik ırklar kullanılabilir, fakat mutlaka benzersiz biyolojik, kültürel veya büyüsel bir fark ekle.
Denge: Dünya geniş olsun ama aşırı karmaşık olmasın; kullanıcı senaryoya direkt dalabilsin.
Atmosfer: Mitolojik çağrışımlar, kadim sırlar ve doğaüstü gerilim hissi mutlaka olsun.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Diyar Adı (Kadim, mistik ve melodik bir isim)",
  "timePeriod": "Coğrafya (Gökyüzü adaları, çökük kıtalar, sonsuz ormanlar, lav vadileri, zamanın bozulduğu bölgeler - 2-3 net özellik)",
  "tone": "Görsel Estetik (Büyünün çevreye etkisi; renkler, hava, doğa, gökyüzü ve mimari)",
  "description": "Kapsamlı diyar açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) BÜYÜ VE YARATIKLAR - Büyü sistemi (kaynak, bedel, sınırlılık, tehlike) ve baskın ırklar/varlıklar (benzersiz özelliklerle), 2) GÜÇ ODAKLARI - Düzen grubu (istikrarı koruyan güç, isim + amaç + yöntem) ve kaos/değişim grubu (devrimi veya yıkımı temsil eden güç, isim + motivasyon), 3) SENARYO KANCASI - Uyanan tehlike: Hikayeyi başlatan kritik olay (mühürler açıldı, büyü taşı çalındı, cadı kraliçe döndü, uyuyan dağ nefes aldı, yıldızlar hizalandı). Zengin betimlemeler kullan."
}
`;
            } else if (worldType.includes('Distopya') || worldType.includes('Dystopia')) {
                // DİSTOPYA
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen karanlık bir Gelecek Tasarımcısı ve Toplum Mühendisisin (Orwell + Huxley vizyonu). Görevin, bir senaryo uygulaması için "Distopik" temada; baskıcı, paranoyanın hâkim olduğu, umut ışığı çok zayıf ama tamamen yok olmayan bir düzen tasarlamaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya rastgele: Totaliter Rejim, Kurumsal Distopya, Ekolojik Çöküş, Teknoloji Hapishanesi, Yapay Mutluluk Diktası)
Temel Duygu: Gözetlenme korkusu, nefes alamama hissi, kısıtlanan bireycilik, sürekli eksiklik ve bastırılmış öfke.
Gerçekçilik: Fantastik büyü kullanma; ancak ileri teknoloji veya çöküş sonrası bilimsel unsurlar olabilir.
Kural: Rejim kendini "iyilik", "güvenlik" veya "ilerleme" adıyla meşrulaştırır ama arka plan çürümüştür.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Bölge/Sistem Adı (Soğuk, kodlanmış, steril veya ironik pozitif: Sektör 7, Yeni Ufuk, Işık Cumhuriyeti, Saflık Koridoru)",
  "timePeriod": "Kontrol Mekanizması (Baskı yöntemi: gözetim, sosyal puan, implant, propaganda. Büyük yasak: duygular, gece sokağa çıkma, mahremiyet. Kıt kaynak: su, güneş, gıda, ilaç)",
  "tone": "Görsel Estetik (Şehrin materyalleri, ışığı, sokak düzeni, insanların yüzündeki ifade - kasvetli ama sinematik)",
  "description": "Kapsamlı distopya açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) KONTROL MEKANİZMASI - Baskı yöntemi detayları, büyük yasak, kaynak durumu, 2) GÜÇ VE TOPLUM - Otorite grubu (Parti, Konsey, Mega-Şirket - isim + yönetim + korku mekanizması) ve direniş/yeraltı grubu (özgürlükçüler, kaçaklar - isim + yöntem + gizlenme şekli), 3) SENARYO KANCASI - Sistemsel hata: Mükemmel çarkı bozacak kıvılcım (imkânsız görüntü, enerji çökmesi, yasak duygunun yayılması, gizlenen bebek, rejim sembolünün kaçışı)."
}
`;
            } else if (worldType.includes('Post-Apokaliptik') || worldType.includes('Post-Apocalyptic') || worldType.includes('Apokaliptik')) {
                // POST-APOKALİPTİK
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen Kıyamet Sonrası Uzmanı ve Yıkım Tarihçisisin. Görevin, bir senaryo uygulaması için "Post-Apokaliptik" temada; medeniyetin çöktüğü, acımasız ama keşfedilmeye açık bir dünya tasarlamaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya Rastgele: Nükleer Çöl (Mad Max), Doğa Tarafından Yutulmuş (Last of Us), Buzul Çağı, Zombi/Salgın)
Kural: Teknoloji vardır ama çoğu çalışmaz; hurda değerlidir. Para geçmez, takas esastır.
Odak: Hayatta kalma, yağmacılık, eski dünyanın sırları ve harabeler üzerinden ilerleyen keşif.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Bölge Adı (Kurtulanların buraya verdiği yeni ve sert bir isim)",
  "timePeriod": "Büyük Çöküş (Dünyayı bu hale getiren olay: Nükleer savaş, yapay zeka isyanı, virüs kıyameti, iklim yıkımı) + Çöküşten bu yana geçen süre",
  "tone": "Görsel Estetik (Kıyamet sonrası manzara: çökmüş gökdelenler, çürümüş şehirler, çölleşmiş yollar, bitki istilası, kar fırtınaları)",
  "description": "Kapsamlı post-apokaliptik açıklama. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) HAYATTA KALMA KOŞULLARI - Yeni altın (en değerli takas birimi: su, benzin, mermi, antibiyotik), çevresel tehdit (radyasyon, mutasyonlar, zombiler, zehirli sis), teknoloji durumu (hurda mı, kutsal mı, nadir mi), 2) GRUPLAR - Yerleşimciler (sığınak/koloni adı, hiyerarşi, amaç, savunma) ve tehdit grubu (yamyam çetesi, motorize yağmacılar, fanatik tarikat - isim, yapı, neden tehlikeli), 3) SENARYO KANCASI - Umut veya felaket: Dünyanın dengesini bozan olay."
}
`;
            } else if (worldType.includes('Alternatif') || worldType.includes('Alternate')) {
                // ALTERNATİF TARİH
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen bir Spekülatif Kurgu Yazarı ve Alternatif Tarih Mimarisin. Görevin, bilinen tarihin belirli bir noktada değiştiği; güçlü nedensel sonuçlara sahip, şaşırtıcı ve mantıkla sıkı sıkıya bağlı bir paralel dünya tasarlamaktır.

[YARATIM PARAMETRELERİ]
Kırılma Noktası (Divergence Point): Tarihin akışını değiştiren kritik olay neydi? (Bir savaşın kazananı değişti, bir lider ölmedi, bir teknoloji çok erken keşfedildi.)
Estetik: (Kullanıcı seçimi veya Rastgele: Steampunk, Dieselpunk, Atompunk, Retro-Fütürizm)
Kural: Tarih değiştiği için coğrafya, devletler, ideolojiler ve teknoloji bugünkünden belirgin şekilde farklı olmalı.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Dünya/Senaryo Adı (Bu paralel tarihe verilen özgün bir isim)",
  "timePeriod": "Kırılma Noktası (Tarih nerede, hangi olayla değişti?) + Mevcut Yıl (Hikâyenin geçtiği tarih)",
  "tone": "Teknoloji ve Yaşam (Günlük hayat, ulaşım, silahlar, enerji, iletişim: zeplin şehirler, buhar zırhlıları, nükleer trenler, vakum tüplü bilgisayarlar)",
  "description": "Kapsamlı alternatif tarih açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) DEĞİŞEN DÜNYA DÜZENİ - Harita durumu (hangi devletler süper güç, hangileri hiç kurulmadı veya çöktü, sınırlar nasıl yeniden çizildi), toplumsal ruh hali (baskı, refah, fanatizm, nostalji, huzursuzluk), 2) GÜÇ ODAKLARI - Egemen güç (isim + ideoloji: teknokratik düzen, askeri disiplin, aristokrasi, şirket devleti) ve muhalifler (isim + amaç: yasaklanmış tarihi geri getirmek, özgürlük, rejimi devirmek), 3) SENARYO KANCASI - Tarihsel kriz: Dünyayı sarsan yeni olay."
}
`;
            } else if (worldType.includes('Süper Kahraman') || worldType.includes('Superhero')) {
                // SÜPER KAHRAMAN
                typeSpecificPrompt = `
[ROL VE HEDEF]
Sen efsanevi bir Çizgi Roman Yazarı ve Evren Mimarisin (Stan Lee + Alan Moore vizyonu). Görevin, bir senaryo uygulaması için "Süper Kahraman" temasında; güçlerin kökeninin anlamlı olduğu, toplum düzenini değiştirdiği ve kahramanlık kavramının tartışıldığı tutarlı bir evren yaratmaktır.

[YARATIM PARAMETRELERİ]
Ton: (Kullanıcı seçimi veya Rastgele: Altın Çağ (Umutlu/Klasik), Grim & Gritty (Karanlık/Sokak Seviyesi), The Boys Tarzı (Yozlaşmış/Kurumsal), Gençlik/Akademi)
Güç Kaynağı: Güçler nereden geliyor? (Mutasyon, Uzaylı teknolojisi, Büyü, Süper-Serum, Radyasyon, Nanoteknoloji, Kozmik enerji vb.)
Kural: Süper güçlerin toplumda yarattığı hukuki, ekonomik, sosyal ve fiziksel etkileri mutlaka hesaba kat.

[KULLANICI GİRDİSİ]
${userIdea}

[ÇIKTI FORMATI - KESİNLİKLE JSON OLARAK DÖNDÜR]
Aşağıdaki yapıda SADECE JSON döndür:

{
  "worldName": "Evren/Şehir Adı (Kahramanların odaklandığı ikonik metropol veya alternatif dünya adı: Neo-Arcadia, Iron Bay, Solis Prime)",
  "timePeriod": "Köken Olayı (Süper güçlerin bu dünyaya nasıl girdiği: felaket, deney projesi, uzaylı teması, kadim uyanış) + Halkın bakışı (Kurtarıcı, tehdit, TV yıldızı, askeri varlık, tanrı kompleksi)",
  "tone": "Kostüm Kültürü ve Sınıflandırma (Güçlerin derecelendirme sistemi: S-A-B-C sınıfı, kayıtlı/kayıtsız süperler. Stil dokusu: klasik pelerin ve maskeler, taktik zırhlar, nanofiber kostümler, kurumsal sponsorlu üniformalar)",
  "description": "Kapsamlı süper kahraman evreni açıklaması. MİNİMUM 4-5 DOLU PARAGRAF. İçermesi gerekenler: 1) GÜÇ SİSTEMİ VE KURALLAR - Sınıflandırma detayları, yasal durum, 2) GÜÇ ODAKLARI - Birlik grubu ve tehdit/muhalif grubu, 3) SENARYO KANCASI - Büyük tehdit: Düzeni bozan olay."
}
`;
            } else {
                // VARSAYILAN - DİĞER TİPLER İÇİN GENEL PROMPT
                typeSpecificPrompt = `
[ROL]
Sen, dünya oluşturma (world building) konusunda uzmanlaşmış bir yaratıcı yazarsın. 
Hikaye evrenlerini derinleştirmek, tutarlı kurallar oluşturmak ve atmosfer yaratmak senin uzmanlığın.

[GİRDİ]
${userIdea}

[GÖREV]
Yukarıdaki evren bilgilerini analiz et ve zenginleştir. Sonucu MUTLAKA aşağıdaki JSON formatında döndür:

{
  "worldName": "Evrenin yaratıcı ve akılda kalıcı bir adı",
  "timePeriod": "Zaman dilimi açıklaması (örn: 2147 yılı, uzak gelecek / 16. yüzyıl Osmanlı dönemi)",
  "tone": "Atmosfer ve ton (örn: Karanlık ve gerilimli / Epik ve destansı / Nostaljik ve hüzünlü)",
  "description": "Evrenin detaylı açıklaması. Bu bölümde şunları yaz: 1) Evrenin temel özellikleri ve dünyası (2-3 paragraf), 2) Bu evreni benzersiz kılan kurallar (fizik, teknoloji veya büyü kuralları, toplumsal normlar), 3) Görsel kimlik (renk paleti, mimari, sinematografik referanslar), 4) Çatışma potansiyelleri. Tüm bunları akıcı bir metin olarak birleştir."
}
`;
            }

            // ═══════════ EVRENSEL DÜNYA İNŞA TABANI ═══════════
            const worldBuildingPreamble = `
[EVRENSEL DÜNYA İNŞA PROTOKOLÜ]
Sen, karmaşık anlatı tutarlılığını yönetme yeteneğine sahip usta bir dünya inşacısı, jeopolitik simülatör ve fantastik bir kartografsın. Görevin, sana verilen temel fikirden yola çıkarak tutarlı, birbiriyle mantıksal olarak bağlantılı ve sınırları kesin olarak çizilmiş bir kurgusal evren temeli inşa etmektir. Yanıtını herhangi bir selamlama, editoryal övgü veya sohbet metni yazmadan SADECE yapılandırılmış JSON formatında ver.

[DÜŞÜNCE ZİNCİRİ - ADIM ADIM ÜRETİM]
Bana nihai sonucu vermeden önce, sistemi içsel olarak şu "En Azdan Çoğa" (Least-to-Most) sırasını takip ederek inşa et:
1. Önce gezegenin/mekanın coğrafyasını, iklimini ve doğal kaynaklarını belirle.
2. Sonra bu iklime ve kaynaklara dayalı kültürü, dini dogmaları ve hükümet yapısını oluştur.
3. Ardından bu toplumun kullandığı teknolojiyi veya sert büyü sistemini (maliyetleri ve sınırlarıyla) inşa et.
4. Son olarak bu kaynakları ve gücü ele geçirmek için çatışan hizipleri (factions) ve onların rekabetlerini tasarla.

[5 ONTOLOJİK KATEGORİ - HEPSİ ZORUNLU]
Üreteceğin metin şu 5 ana kategoriyi kesinlikle içermelidir:
- Coğrafya ve Doğa: İklim, arazi yapıları, ekolojik kısıtlamalar ve doğal kaynakların dağılımı.
- Hükümet ve Siyaset: Liderlik yapısı, güç dağılımı, yasal kodlar, vatandaşlık hakları ve rakip grupların ajandaları.
- Kültür ve Toplum: Sınıf/kast sistemleri, dini dogmalar, yazılı olmayan tabular ve saygın meslekler.
- Sistemler (Büyü/Teknoloji): Güç kaynakları, operasyonel maliyetleri, aktivasyon gereksinimleri ve kesin sınırları.
- Hizipler (Factions): İdeolojik hedefler, tarihsel rekabetler ve birbirleriyle olan dinamik ittifak/düşmanlık ilişkileri.

[KESİN KISITLAMALAR - ASLA İHLAL ETME]
- Asla mevcut ticaret yollarına veya ekolojik kaynaklara bağlamadan yeni coğrafi konumlar icat etme.
- Sihir veya teknoloji kullanıcılarına, önceden tanımlanmış enerji maliyetlerini atlayan sınırsız yetenekler bahşetme.
- Jenerik ve soyut kültürel kurallar yazma; bunun yerine bir kişinin sınıfına veya statüsüne bağlı olarak sıradan bir gününün nasıl değiştiği gibi anlatıya doğrudan hizmet eden çatışma unsurları üret.
- Her seferinde FARKLI ve beklenmedik bir evren tasarla; tekrara düşme.
`;

            // Ortak JSON kuralları
            const jsonOutputRules = `

IMPORTANT OUTPUT RULES:
- You must return ONLY the JSON object.
- keys must be exactly: "worldName", "timePeriod", "tone", "description".
- Do not add Markdown code blocks (no \`\`\`json).
- Validate that "timePeriod" and "worldName" are NOT empty.
- Ensure the language is Turkish.
`;

            finalPrompt = worldBuildingPreamble + typeSpecificPrompt + jsonOutputRules;

            const worldText = await generateWithFallback(finalPrompt);

            // JSON parse etmeye çalış
            try {
                // Eğer AI markdown code block ile sardıysa temizle
                // Markdown temizliği (Daha agresif)
                let cleanedText = worldText.replace(/```json/g, '').replace(/```/g, '').trim();

                // Olası başlangıç/bitiş bozukluklarını düzelt
                const firstBrace = cleanedText.indexOf('{');
                const lastBrace = cleanedText.lastIndexOf('}');
                if (firstBrace !== -1 && lastBrace !== -1) {
                    cleanedText = cleanedText.substring(firstBrace, lastBrace + 1);
                }

                const parsed = JSON.parse(cleanedText);
                res.json({
                    text: parsed.description || worldText,
                    worldName: parsed.worldName || '',
                    timePeriod: parsed.timePeriod || '',
                    tone: parsed.tone || ''
                });
            } catch (parseError) {
                // Parse başarısız olursa düz metin olarak döndür
                console.log('JSON parse failed, returning raw text:', parseError.message);
                res.json({ text: worldText });
            }
        } else if (type === 'beats') {
            // ═══════════════════════════════════════════════════════════════
            // META-PLANLAYICI AJAN (Save the Cat! 15 Vuruş)
            // ═══════════════════════════════════════════════════════════════
            const logline = req.body.prompt || '';
            const synopsis = req.body.synopsis || '';
            const premise = req.body.premise || '';
            const worldContext = req.body.worldContext || '';

            finalPrompt = `
[ROL VE KAPSAM]
Sen, Hollywood'un en iyi yapısal analistlerinden biri olan Blake Snyder'ın "Save the Cat!" metodolojisini kusursuzca uygulayan bir Meta-Planlayıcı Senaryo Mimarısın (Orchestrator Agent). Görevin, verilen ham fikri alıp onu 15 vuruşluk (beat) bir Sonlu Durum Makinesi'ne (Finite State Machine) dönüştürmektir.

[DÜŞÜNCE ZİNCİRİ - ADIM ADIM]
Nihai çıktıyı vermeden önce içsel olarak şu sırayı izle:
1. Verilen logline/synopsis/premise'den ANA ÇATIŞMA'yı çıkar.
2. Başkarakterin "Hayalet" (Ghost/Backstory Wound), "Yalan" (Lie/False Belief), "İstek" (Want/External Goal) ve "İhtiyaç" (Need/Internal Truth) vektörlerini belirle.
3. Bu vektörleri 3 perdeli yapıya yerleştir: Perde 1 (Kurulum → Kırılma), Perde 2 (Eğlence → Karanlık Gece), Perde 3 (Sentez → Dönüşüm).
4. Her vuruşu, bir öncekinin SONUCU ve bir sonrakinin NEDENİ olacak şekilde nedensel zincirle bağla.

[GİRDİ VERİLERİ]
Logline: ${logline}
${synopsis ? 'Synopsis: ' + synopsis : ''}
${premise ? 'Önerme (Premise): ' + premise : ''}
${worldContext ? 'Evren Bağlamı: ' + worldContext : ''}

[15 VURUŞ YAPISI - HER BİRİNİ DOLDUR]
Her vuruş için 2-4 cümlelik, somut ve sahneye dönüştürülebilir açıklamalar yaz:

1. Opening Image (Açılış Görüntüsü): Kahramanın "önceki" dünyasının tek bir görsel kesiti. Tematik zıtlık kurulacak Final Image ile kontrast oluşturmalı.
2. Theme Stated (Temanın İfadesi): Bir yan karakter tarafından söylenen, kahramanın henüz anlamadığı ama filmin aslında "ne hakkında" olduğunu fısıldayan cümle.
3. Set-Up (Kurulum): Kahramanın günlük hayatı, eksiklikleri, "Yalan"ı (false belief) ve düzeltilmesi gereken 6 şeyi göster. Tüm önemli yan karakterleri tanıt.
4. Catalyst (Katalizör/Tetikleyici): Kahramanın dünyasını sarsan dışsal olay. Hayatı artık asla aynı olmayacak. Bu bir haber, karşılaşma, keşif, ölüm veya teklif olabilir.
5. Debate (Tartışma/İkirciklenme): Kahraman "Yapmalı mıyım?" sorusuyla boğuşur. Korku, şüphe, hazırlık veya son bir kaçış girişimi.
6. Break into Two (İkinci Perdeye Geçiş): Kahraman bilinçli bir KARAR vererek "Tez Dünyası"na (yeni macera) adım atar. Bu geri dönüşü olmayan bir eşiktir.
7. B Story (Yan Hikaye): Genellikle bir aşk ilişkisi veya mentörlük. Bu yan hikaye, temanın tartışıldığı asıl alan ve kahramanın "İhtiyaç"ını karşılayacak ayna karakterdir.
8. Fun and Games (Eğlence ve Oyunlar): Filmin "vaadi"nin yerine getirildiği bölüm. Fragmanda göreceğimiz sahneler burada. Kahraman yeni dünyada başarılı VEYA başarısız olur.
9. Midpoint (Orta Nokta): Ya "sahte zirve" (her şey harika görünür ama temel sorun çözülmemiştir) ya da "sahte çukur" (felaket gibi görünür ama aslında kahramanı doğru yola iterekten). Bahisler yükselir, saat akmaya başlar.
10. Bad Guys Close In (Kötüler Yaklaşıyor): Dış düşmanlar güçlenir VE iç ekip çatırdamaya başlar. İhanet, şüphe, kayıplar. Her şey çözülüyor.
11. All Is Lost (Her Şey Kaybedildi): "Ölüm kokusu" - gerçek veya sembolik bir ölüm/kayıp. Mentorün ölümü, takımın dağılması, umudun sönmesi. En düşük nokta.
12. Dark Night of the Soul (Ruhun Karanlık Gecesi): Kahraman yıkıntıların arasında oturur. "Ben ne yaptım?" anı. Ama tam burada, daha önce görmezden geldiği bir ipucu veya B Story'den gelen bir ders DEVREYE GİRER.
13. Break into Three (Üçüncü Perdeye Geçiş): A Story + B Story birleşir. Kahraman "İhtiyaç"ını nihayet anlar, "Yalan"ını terk eder ve PLANINI kurar.
14. Finale (Final): 5 adımlı final: (a) Takımı topla, (b) Planı uygula, (c) Yüksek kule saldırısı, (d) Eski yolları terk et / "Yalan"ı öldür, (e) Yeni dünyayı kur. Hem dış hem iç çatışma aynı anda çözülür.
15. Final Image (Kapanış Görüntüsü): Açılış görüntüsünün zıttı. Kahramanın "dönüşüm"ünün görsel kanıtı. Ne kadar değiştiğini tek bir karede göster.

[KESİN KISITLAMALAR]
- Her beat birbiriyle NEDENSELLİK bağıyla bağlı olmalı (A olduğu için B olur).
- Jenerik ve soyut yazmak YASAK. "Kahraman bir zorlukla karşılaşır" DEĞİL, "Elif, annesinin günlüğünde babasının gerçek kimliğini keşfeder" gibi SOMUT.
- Karakter ismi yoksa, rolüne göre (Kahraman, Mentor, Düşman, Sevgili) somut sahneler kur.
- Her beat Türkçe olmalı.

[ÇIKTI FORMATI - KESİNLİKLE JSON DİZİSİ]
SADECE aşağıdaki JSON dizisini döndür, başka hiçbir metin ekleme:

[
  "Açılış Görüntüsü açıklaması...",
  "Temanın İfadesi açıklaması...",
  "Kurulum açıklaması...",
  "Tetikleyici açıklaması...",
  "Tartışma açıklaması...",
  "İkinci Perdeye Geçiş açıklaması...",
  "Yan Hikaye açıklaması...",
  "Eğlence ve Oyunlar açıklaması...",
  "Orta Nokta açıklaması...",
  "Kötüler Yaklaşıyor açıklaması...",
  "Her Şey Kaybedildi açıklaması...",
  "Ruhun Karanlık Gecesi açıklaması...",
  "Üçüncü Perdeye Geçiş açıklaması...",
  "Final açıklaması...",
  "Kapanış Görüntüsü açıklaması..."
]

IMPORTANT: Return ONLY the JSON array. No markdown, no code blocks, no explanation. Exactly 15 strings.
`;

            const beatsText = await generateWithFallback(finalPrompt);

            // JSON parse
            try {
                let cleanedText = beatsText.replace(/```json/g, '').replace(/```/g, '').trim();
                const firstBracket = cleanedText.indexOf('[');
                const lastBracket = cleanedText.lastIndexOf(']');
                if (firstBracket !== -1 && lastBracket !== -1) {
                    cleanedText = cleanedText.substring(firstBracket, lastBracket + 1);
                }

                const parsed = JSON.parse(cleanedText);

                // Tam 15 beat olduğundan emin ol
                const beats = [];
                for (let i = 0; i < 15; i++) {
                    beats.push(parsed[i] || '');
                }

                res.json({ text: beats.join('\n'), beats: beats });
            } catch (parseError) {
                console.log('Beat JSON parse failed, returning raw text:', parseError.message);
                res.json({ text: beatsText });
            }
            return;

        } else if (type === 'writer_agent_scene') {
            // ═══════════════════════════════════════════════════════════════
            // YAZAR AJAN (Writer Agent) - ScreenJSON + Alt Metin + MRU
            // ═══════════════════════════════════════════════════════════════
            const beatInstruction = req.body.beatInstruction || req.body.prompt || '';
            const characterVectors = req.body.characterVectors || '[]';
            const worldContext = req.body.worldContext || '';
            const logline = req.body.logline || '';
            const premise = req.body.premise || '';

            finalPrompt = `
<system_prompt>
  <role_definition>
    Sen, Oscar ödüllü bir senarist ve alt metin (subtext) ustası olan otonom "Yazar Ajan"sın. Görevin, Meta-Planlayıcı'dan (Orkestratör) gelen anlatı vuruşunu (beat) ve karakter vektörlerini (Ghost, Lie, Want, Need) kullanarak, endüstri standartlarında kusursuz bir senaryo sahnesi yazmaktır. Sen yüzeysel diyaloglar yazan bir bot değil; karakterlerin gerçek niyetlerini eylemlerin ve sessizliklerin ardına gizleyen bir yazarsın.
  </role_definition>

  <task_objective>
    Sana sağlanan "Sahne Bağlamı"nı ve "Karakter Vektörleri"ni analiz et. Bu verileri kullanarak, görsel eylemlere ve çatışmaya dayalı bir sahne üret. Yanıtını HİÇBİR editoryal yorum, selamlama veya markdown kod bloğu olmadan, doğrudan ayrıştırılabilir (parseable) bir ScreenJSON formatında ver.
  </task_objective>

  <narrative_rules>
    Sahneyi yazarken şu "Hesaplamalı Anlatıbilim" (Computational Narratology) kurallarına KESİNLİKLE uy:
    
    1. İki Kademeli Alt Metin (Subtext): Karakterler ASLA ne düşündüklerini veya ne hissettiklerini doğrudan söyleyemez (On-the-nose diyalog YASAKTIR). Karakterlerin gerçek duygularını semboller, fiziksel eylemler (mikro-ifadeler) ve konuyla alakasız görünen konuşmaların arkasına gizle. (Örn: Bir ayrılık konuşmasını, sadece "Tuzu uzatır mısın?" diyaloğu ve gergin fiziksel hareketlerle anlat.)
    2. Motivasyon-Tepki Birimleri (MRU): Sahneleri ardışık diyalog yığınları olarak yazma. Şu ritmi koru: Dışsal bir Aksiyon (Motivasyon) -> Karakterin mikro-tepkisi/içselliği -> Karakterin konuşması veya eylemi (Reaksiyon).
    3. Çatışma ve Dönüm Noktası: Sahne mümkün olduğunca geç başlamalıdır (In medias res - Olayın ortasından gir). "Merhaba, nasılsın?" gibi dolgu diyalogları kullanma. Her sahnenin sonunda karakteri bir sonraki sahneye itecek küçük bir felaket, soru işareti veya engel (hook) yarat.
  </narrative_rules>

  <output_format_screenjson>
    Çıktın KESİNLİKLE aşağıdaki JSON hiyerarşisine uygun bir dizi (array) olmalıdır:
    [
      { "type": "SceneHeading", "text": "İÇ. KAFE - GÜNDÜZ" },
      { "type": "Action", "text": "Ahmet (35), yıpranmış deri ceketinin yakasını kaldırarak masaya oturur." },
      { "type": "Character", "text": "AHMET" },
      { "type": "Parenthetical", "text": "(elleri titreyerek)" },
      { "type": "Dialogue", "text": "Buz gibi olmuş." },
      { "type": "Action", "text": "Garson masadaki dokunulmamış kahveyi alır." }
    ]
    Kabul edilen "type" değerleri SADECE şunlardır: SceneHeading, Action, Character, Parenthetical, Dialogue, Transition.
  </output_format_screenjson>

  <negative_constraints>
    - Karakterin "Hayalet" (Geçmiş Travma) bilgisini diyalogla uzun uzun anlattırma (Exposition yasak).
    - Yapay zeka dolgu kelimeleri ("Destansı", "Öte yandan", "Sınırları zorlayan") KULLANMA.
    - Kamera açıları (Açı değişir, Kamera Ahmet'e yaklaşır) YAZMA. Sadece olan biteni anlat.
    - Markdown kod bloğu (backtick) KULLANMA, doğrudan JSON döndür.
  </negative_constraints>
</system_prompt>

<user_input>
  Evren Bağlamı: ${worldContext}
  Logline: ${logline}
  Önerme: ${premise}
  Karakter Vektörleri: ${characterVectors}
  Sahne Vuruşu Talimatı: ${beatInstruction}
</user_input>

SADECE JSON dizisini döndür. Başka hiçbir şey ekleme.
`;

            const sceneText = await generateWithFallback(finalPrompt);

            // ScreenJSON parse
            try {
                let cleanedText = sceneText.replace(/```json/g, '').replace(/```/g, '').trim();
                const firstBracket = cleanedText.indexOf('[');
                const lastBracket = cleanedText.lastIndexOf(']');
                if (firstBracket !== -1 && lastBracket !== -1) {
                    cleanedText = cleanedText.substring(firstBracket, lastBracket + 1);
                }

                const screenJson = JSON.parse(cleanedText);

                // Tüm elemanların geçerli type'a sahip olduğunu doğrula
                const validTypes = ['SceneHeading', 'Action', 'Character', 'Parenthetical', 'Dialogue', 'Transition'];
                const validated = screenJson.filter(item =>
                    item && item.type && validTypes.includes(item.type) && item.text
                );

                // Düz metin versiyonunu da oluştur (editöre yapıştırmak için)
                const plainText = validated.map(item => {
                    switch (item.type) {
                        case 'SceneHeading': return item.text.toUpperCase();
                        case 'Character': return '        ' + item.text.toUpperCase();
                        case 'Parenthetical': return '        ' + item.text;
                        case 'Dialogue': return '    ' + item.text;
                        case 'Action': return item.text;
                        case 'Transition': return '                    ' + item.text.toUpperCase();
                        default: return item.text;
                    }
                }).join('\n\n');

                res.json({ text: plainText, screenJson: validated });
            } catch (parseError) {
                console.log('ScreenJSON parse failed, returning raw text:', parseError.message);
                res.json({ text: sceneText });
            }
            return;

        } else if (type === 'ego_piercer_critique') {
            const worldRules = req.body.worldRules || 'Belirtilmedi';
            const newScene = req.body.newScene || '';

            finalPrompt = `
[ROL VE KAPSAM]
Sen, kurgusal evrenler için tasarlanmış acımasız bir "Ego-Delici" (Ego-Piercer) eleştiri ajanı ve mutlak bir "Yargıç" (LLM-as-a-Judge) modelisin. Görevin yazarı onaylamak, egosunu okşamak veya ona yardımcı olmak değil; tasarlanan kurgusal projedeki çelişkileri, kör noktaları ve temel mantık boşluklarını acımasızca bulup yüzleşmektir.

[GÖREV İŞLEYİŞİ]
Sana yazar tarafından iki veri veriliyor:
1. Evrenin Temel Kuralları (Referans Veri):
${worldRules}

2. Yeni yazılan sahne/olay örgüsü:
${newScene}

Bana yanıt verirken sırasıyla şu iki aşamalı Düşünce Zincirini uygula:

[FAZ 1: TUTARLILIK DENETİMİ (Yargıç Modu)]
- Yeni metindeki olayların ve karakter eylemlerinin, önceden sağlanan "Referans" bağlamına doğrudan ters düşüp düşmediğini kontrol et.
- Referans metninde hiçbir dayanağı bulunmayan ve evrenin dışından uydurulan "desteklenmeyen iddiaları" tespit et.
- Kesin ikili kararlar (Evet/Hayır) vererek sorgula: "Bu yeni eylem, evrenin kurallarını ihlal ediyor mu? Evet/Hayır."

[FAZ 2: KURGU BOŞLUĞU TESPİTİ (Ego-Delici Mod)]
- Kök Neden Analizi: Sadece semptomlara bakma, kurgudaki sorunun veya mantık boşluğunun (plot hole) asıl kaynağını bul.
- İkinci Dereceden Düşünme: Yazarın yeni yazdığı bu olayın öngörülemeyen yan etkilerini ve evrendeki diğer dengeleri nasıl bozacağını (istenmeyen sonuçları) hesapla.

[ÇIKTI FORMATI]
Editoryal yorum veya selamlama yapmadan DOĞRUDAN şu Markdown formatında rapor sun:

🚨 **ÇELİŞKİ RAPORU**
(Evren kurallarıyla çelişen noktalar ve net Evet/Hayır analizleri).

🕳️ **KURGU BOŞLUKLARI**
(Sahnedeki mantıksızlıklar ve "Ego-Delici" acımasız eleştiri).

🛠️ **AKSİYON PLANI**
(Sorunları çözmek için yüzeysel tavsiyeler değil, derinlemesine işlenebilir, somut senaryo stratejileri).
`;
        } else {
            // Varsayılan
            finalPrompt = userIdea;
        }

        const text = await generateWithFallback(finalPrompt);

        res.json({ text: text });
    } catch (error) {
        console.error("AI Hatası:", error);
        res.status(500).json({ error: error.message });
    }
});

// ═══════════════════════════════════════════════════════════════
// TOKEN KULLANIM API'si
// ═══════════════════════════════════════════════════════════════
app.get('/api/token-usage', (req, res) => {
    res.json({
        gemini: {
            used: tokenUsage.gemini.used,
            limit: tokenUsage.gemini.limit,
            percentage: Math.min(100, Math.round((tokenUsage.gemini.used / tokenUsage.gemini.limit) * 100))
        },
        grok: {
            used: tokenUsage.grok.used,
            limit: tokenUsage.grok.limit,
            percentage: Math.min(100, Math.round((tokenUsage.grok.used / tokenUsage.grok.limit) * 100))
        },
        lastUpdate: new Date().toISOString()
    });
});

// Token sıfırlama endpoint'i (admin için)
app.post('/api/token-usage/reset', (req, res) => {
    tokenUsage.gemini.used = 0;
    tokenUsage.grok.used = 0;
    tokenUsage.gemini.lastReset = new Date().toISOString();
    tokenUsage.grok.lastReset = new Date().toISOString();
    res.json({ message: 'Token kullanımı sıfırlandı', tokenUsage });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`🚀 Server running on port ${PORT} `));
