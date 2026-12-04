# -*- coding: utf-8 -*-
"""
Basis pengetahuan: daftar kelas, prompt zero-shot, dan rekomendasi perawatan melon hidroponik.

Nama folder kelas di dataset HARUS sama dengan kunci (key) di BUAH / FASE / PENYAKIT.
Nilai EC/pH adalah ACUAN UMUM melon hidroponik (irigasi tetes / substrat);
sesuaikan dengan varietas, rekomendasi benih, dan kondisi greenhouse Anda.
"""

TASKS = {
    "buah": "Kondisi Buah (Bagus/Busuk)",
    "penyakit": "Penyakit Daun",
    "fase": "Fase Pertumbuhan",
}

# ---------------------------------------------------------------------------
# KONDISI BUAH  (foto: buah melon)
# ---------------------------------------------------------------------------
BUAH = {
    "buah_bagus": {
        "nama": "Buah Bagus / Sehat",
        "emoji": "✅",
        "level": "aman",
        "penyebab": "-",
        "gejala": "Kulit buah utuh, keras, warna merata, jaring (net) bersih tanpa bercak basah, jamur, atau pembusukan.",
        "penanganan": [
            "Buah dalam kondisi baik dan layak diteruskan perawatannya hingga panen / layak dipasarkan.",
            "Jaga kestabilan penyiraman & EC agar kulit buah tidak retak menjelang panen.",
            "Pastikan buah digantung dengan kuat dan tidak bersentuhan langsung dengan media lembap.",
        ],
    },
    "buah_busuk": {
        "nama": "Buah Busuk / Rusak",
        "emoji": "🥀",
        "level": "tinggi",
        "penyebab": "Infeksi jamur/bakteri (busuk lunak, busuk pangkal buah, antraknosa buah, phytophthora), sengatan lalat buah, atau retak kulit lalu terinfeksi",
        "gejala": "Terdapat bercak cokelat/hitam cekung, kulit melunak/berair, tumbuh jamur putih/abu-abu, bau asam/busuk, atau buah retak parah.",
        "penanganan": [
            "Segera petik dan pisahkan buah busuk, masukkan kantong tertutup lalu buang jauh dari greenhouse (jangan ditinggal di lantai).",
            "Sterilkan gunting/pisau dan tangan sebelum menyentuh tanaman lain agar spora/bakteri tidak menular.",
            "Cek kelembapan greenhouse & kurangi percikan air ke buah; pasang perangkap lalat buah jika ada bekas tusukan.",
            "Periksa buah lain di tanaman sekitar untuk mencegah penyebaran.",
        ],
    },
}

# ---------------------------------------------------------------------------
# FASE PERTUMBUHAN  (foto: seluruh tanaman / bagian atas tanaman)
# ---------------------------------------------------------------------------
FASE = {
    "1_semai": {
        "urutan": 1,
        "persen": 15,
        "nama": "Pembibitan / Semai",
        "emoji": "🌱",
        "hst": (0, 14),
        "ec": "0,8 – 1,2 mS/cm",
        "ppm": "400 – 600 ppm",
        "ph": "5,5 – 6,0",
        "ciri": "Benih berkecambah, muncul 2 daun lembaga (kotiledon) hingga 1–3 daun sejati di tray semai / rockwool.",
        "indikator_lanjut": "Siap pindah tanam ke sistem hidroponik jika sudah muncul 2–3 daun sejati & akar putih sehat menembus media.",
        "tahap_berikutnya": "🌿 Tahap 2: Vegetatif",
        "tindakan": [
            "Jaga kelembapan rockwool/cocopeat, hindari genangan (rawan rebah semai / damping off).",
            "Berikan cahaya matahari pagi/lampu growlight cukup agar bibit tidak etiolasi (batang tinggi kurus).",
            "Mulai nutrisi AB Mix dosis rendah (0,8–1,2 mS/cm) setelah daun sejati pertama muncul.",
        ],
    },
    "2_vegetatif": {
        "urutan": 2,
        "persen": 35,
        "nama": "Vegetatif (Pertumbuhan Batang & Daun)",
        "emoji": "🌿",
        "hst": (10, 30),
        "ec": "1,5 – 2,0 mS/cm",
        "ppm": "750 – 1.000 ppm",
        "ph": "5,5 – 6,5",
        "ciri": "Batang utama memanjang cepat, daun melebar dan rimbun, sulur aktif melilit tali ajir.",
        "indikator_lanjut": "Memasuki pembungaan saat batang mencapai ruas 8–10 dan mulai muncul kuncup bunga kuning.",
        "tahap_berikutnya": "🌼 Tahap 3: Pembungaan",
        "tindakan": [
            "Lilitkan batang utama ke tali ajir secara rutin searah jarum jam.",
            "Pangkas tunas air/cabang ketiak pada ruas 1–8 (sistem 1 batang utama).",
            "Pantau hama vektor virus (kutu daun, kutu kebul, thrips) dengan perangkap kuning.",
        ],
    },
    "3_pembungaan": {
        "urutan": 3,
        "persen": 55,
        "nama": "Pembungaan & Penyerbukan",
        "emoji": "🌼",
        "hst": (22, 38),
        "ec": "2,0 – 2,5 mS/cm",
        "ppm": "1.000 – 1.250 ppm",
        "ph": "5,5 – 6,5",
        "ciri": "Muncul bunga jantan lalu bunga betina (terlihat bakal buah bulat kecil di pangkal kelopak bunga kuning).",
        "indikator_lanjut": "Penyerbukan berhasil bila bakal buah membesar cepat seukuran telur ayam dalam 4–6 hari.",
        "tahap_berikutnya": "🍈 Tahap 4: Pembentukan & Pembesaran Buah",
        "tindakan": [
            "Pelihara cabang buah di ruas 9–13, buang cabang lain.",
            "Lakukan penyerbukan manual pagi hari (± 07.00–10.00) bila di dalam greenhouse tertutup tanpa lebah.",
            "Pasang label tanggal penyerbukan di tangkai untuk menghitung hari panen.",
        ],
    },
    "4_pembentukan_buah": {
        "urutan": 4,
        "persen": 80,
        "nama": "Pembentukan & Pembesaran Buah",
        "emoji": "🍈",
        "hst": (32, 60),
        "ec": "2,5 – 3,0 mS/cm",
        "ppm": "1.250 – 1.500 ppm",
        "ph": "5,5 – 6,5",
        "ciri": "Buah membesar pesat; pada melon jaring (net), guratan net mulai muncul dan menebal.",
        "indikator_lanjut": "Mendekati panen saat ukuran buah berhenti membesar, net penuh merata, dan tangkai mulai menua.",
        "tahap_berikutnya": "🧺 Tahap 5: Siap Panen",
        "tindakan": [
            "Seleksi buah: sisakan 1 (maks. 2) buah paling simetris dan mulus per tanaman.",
            "Gantung/topang buah dengan tali atau jaring buah agar tangkai tidak patah.",
            "Pangkas pucuk utama (topping) di ruas ± 25 agar nutrisi fokus ke pembesaran buah.",
            "Jaga jadwal irigasi tetes stabil agar kulit buah tidak pecah (cracking).",
        ],
    },
    "5_siap_panen": {
        "urutan": 5,
        "persen": 100,
        "nama": "Siap Panen (Pematangan)",
        "emoji": "🧺",
        "hst": (60, 90),
        "ec": "3,0 – 3,5 mS/cm",
        "ppm": "1.500 – 1.750 ppm",
        "ph": "5,5 – 6,5",
        "ciri": "Net penuh dan menonjol, warna kulit berubah cerah/kekuningan, muncul retakan cincin di pangkal tangkai, aroma harum.",
        "indikator_lanjut": "Siap dipanen! Cek kemanisan dengan refraktometer (target ≥ 13 °Brix).",
        "tahap_berikutnya": "✅ Selesai siklus — panen & sanitasi greenhouse",
        "tindakan": [
            "Kurangi volume penyiraman 5–7 hari sebelum panen (stres air ringan) agar kadar gula (Brix) naik.",
            "Panen pagi hari saat suhu sejuk, potong tangkai berbentuk huruf T.",
            "Simpan di tempat teduh 1–2 hari agar aroma & kemanisan optimal.",
        ],
    },
}

# ---------------------------------------------------------------------------
# PENYAKIT DAUN  (foto: close-up daun)
# ---------------------------------------------------------------------------
PENYAKIT = {
    "sehat": {
        "nama": "Daun Sehat",
        "emoji": "✅",
        "level": "aman",
        "penyebab": "-",
        "gejala": "Daun hijau merata, tidak ada bercak, serbuk, atau belang.",
        "penanganan": [
            "Pertahankan sirkulasi udara dan kebersihan greenhouse.",
            "Lanjutkan pemantauan rutin minimal 2–3 kali seminggu.",
        ],
    },
    "embun_tepung": {
        "nama": "Embun Tepung (Powdery Mildew)",
        "emoji": "⚪",
        "level": "sedang",
        "penyebab": "Jamur Podosphaera xanthii",
        "gejala": "Serbuk putih seperti tepung di permukaan atas daun, lama-lama daun menguning dan kering.",
        "penanganan": [
            "Buang daun yang terinfeksi berat, masukkan kantong lalu musnahkan.",
            "Perbaiki sirkulasi udara; kurangi kerimbunan daun.",
            "Semprot fungisida berbahan aktif sulfur, kalium bikarbonat, atau azoksistrobin / difenokonazol (rotasi bahan aktif).",
        ],
    },
    "embun_bulu": {
        "nama": "Embun Bulu (Downy Mildew)",
        "emoji": "🟨",
        "level": "tinggi",
        "penyebab": "Oomycete Pseudoperonospora cubensis",
        "gejala": "Bercak kuning bersudut dibatasi tulang daun; bagian bawah daun ada lapisan abu-abu keunguan.",
        "penanganan": [
            "Turunkan kelembapan: buka ventilasi, hindari daun basah di malam hari.",
            "Buang daun bergejala.",
            "Fungisida protektif (mankozeb, propineb) dan sistemik (dimetomorf, metalaksil) secara bergantian.",
            "Menyebar sangat cepat: periksa tanaman di sekitarnya hari ini juga.",
        ],
    },
    "antraknosa": {
        "nama": "Antraknosa",
        "emoji": "🟤",
        "level": "tinggi",
        "penyebab": "Jamur Colletotrichum orbiculare",
        "gejala": "Bercak bulat cokelat kehitaman, bagian tengah mengering dan bisa berlubang; pada buah bercak cekung.",
        "penanganan": [
            "Buang dan musnahkan bagian terinfeksi; sterilkan gunting pangkas.",
            "Hindari percikan air ke daun.",
            "Fungisida mankozeb, klorotalonil, atau azoksistrobin (rotasi).",
        ],
    },
    "virus_mosaik": {
        "nama": "Virus Mosaik (CMV / WMV / ZYMV)",
        "emoji": "🦠",
        "level": "tinggi",
        "penyebab": "Virus, ditularkan kutu daun (aphid) dan alat pangkas",
        "gejala": "Daun belang hijau tua–hijau muda, keriting/mengecil, tanaman kerdil, buah berbintil.",
        "penanganan": [
            "TIDAK ADA OBAT. Cabut dan musnahkan tanaman terinfeksi agar tidak menular.",
            "Kendalikan vektor: perangkap kuning, insektisida/nabati (mis. neem) untuk kutu daun.",
            "Cuci tangan dan sterilkan alat setelah menyentuh tanaman sakit.",
        ],
    },
    "gummy_stem_blight": {
        "nama": "Bercak Daun / Gummy Stem Blight",
        "emoji": "🟫",
        "level": "tinggi",
        "penyebab": "Jamur Didymella bryoniae",
        "gejala": "Bercak cokelat dari tepi daun berbentuk huruf V; pada batang luka basah mengeluarkan getah merah kecokelatan.",
        "penanganan": [
            "Jaga pangkal batang tetap kering; buang daun bawah yang tua.",
            "Oleskan/semprot fungisida difenokonazol atau azoksistrobin pada luka batang.",
            "Sanitasi sisa tanaman setelah panen.",
        ],
    },
}

CLASSES = {"buah": BUAH, "penyakit": PENYAKIT, "fase": FASE}

LEVEL_WARNA = {"aman": "success", "sedang": "warning", "tinggi": "error"}

# ---------------------------------------------------------------------------
# PROMPT ZERO-SHOT (Bahasa Inggris untuk model CLIP agar akurasi optimal)
# ---------------------------------------------------------------------------
CLIP_PROMPTS = {
    "buah": {
        "buah_bagus": [
            "a photo of a fresh healthy melon fruit with clean intact skin",
            "a good quality ripe cantaloupe muskmelon fruit with no rot or blemishes",
            "a clean undamaged green or netted melon fruit growing in a greenhouse",
            "a fresh healthy melon fruit ready to eat",
        ],
        "buah_busuk": [
            "a photo of a rotten decaying melon fruit with dark brown soft rot spots",
            "a spoiled moldy cantaloupe muskmelon fruit covered in mold and fungal decay",
            "a damaged rotten melon fruit with sunken black lesions or split cracked rotting flesh",
            "a diseased rotten melon fruit with brown necrosis and mushy spots",
        ],
    },
    "penyakit": {
        "sehat": [
            "a close-up photo of a healthy green melon leaf with no spots or disease",
            "a fresh clean green cucurbit plant leaf without blemishes or yellowing",
            "a healthy vibrant green melon vine leaf",
        ],
        "embun_tepung": [
            "a melon leaf covered with white powdery mildew fungal spots like white flour",
            "powdery mildew plant disease showing white dust patches on a green leaf",
            "a cucurbit leaf with white powdery coating on the upper surface",
        ],
        "embun_bulu": [
            "a melon leaf with angular yellow mosaic spots bounded by leaf veins from downy mildew",
            "downy mildew plant disease showing blocky yellow chlorotic patches on a leaf",
            "a cucurbit leaf with yellow angular lesions and grayish fungal fuzz underneath",
        ],
        "antraknosa": [
            "a melon leaf with dark brown circular anthracnose spots with dry cracked centers",
            "anthracnose leaf disease showing round dark necrotic spots and holes on a green leaf",
            "a cucurbit leaf with sunken reddish brown circular fungal lesions",
        ],
        "virus_mosaik": [
            "a melon leaf with mottled light and dark green mosaic virus pattern and curled distorted shape",
            "cucumber mosaic virus on a wrinkled curled mottled green plant leaf",
            "a deformed crinkled cucurbit leaf with green and yellow mottling",
        ],
        "gummy_stem_blight": [
            "a melon leaf with large brown V-shaped necrotic blight lesions along the leaf margins",
            "gummy stem blight disease showing dry brown dead leaf edges and dark stem canker",
            "a cucurbit leaf with dark brown water-soaked blight spreading from the edge",
        ],
    },
    "fase": {
        "1_semai": [
            "a small melon seedling sprout with cotyledons and two tiny leaves in a nursery tray",
            "a young baby melon plant seedling just germinated in rockwool or cocopeat",
            "tiny melon sprouts in a seedling tray",
        ],
        "2_vegetatif": [
            "a growing vegetative melon vine with green leaves climbing a vertical string in a greenhouse without flowers or fruit",
            "a young leafy melon plant climbing a trellis with stems and green foliage only",
            "vegetative stage hydroponic melon plant with green leaves and tendrils",
        ],
        "3_pembungaan": [
            "a melon plant with bright yellow melon flowers blooming on the vine",
            "flowering stage melon plant showing yellow blossoms and small female flower buds",
            "yellow cucurbit flowers blooming on a green melon vine in a greenhouse",
        ],
        "4_pembentukan_buah": [
            "a small immature green melon fruit growing and hanging on a vine in a greenhouse",
            "developing young melon fruit supported by a net or string on a hydroponic plant",
            "growing unripe green muskmelon fruit expanding on the vine",
        ],
        "5_siap_panen": [
            "a large mature ripe netted cantaloupe melon fruit ready for harvest",
            "a full-sized ripe muskmelon fruit with dense raised netting and golden yellowish skin",
            "harvest-ready ripe melon fruit hanging on a vine or freshly harvested",
        ],
    },
}


# ---------------------------------------------------------------------------
# GATE VALIDASI OBJEK KAMERA & PENGENALAN MULTI-BUAH (Melon + Semua Buah)
# ---------------------------------------------------------------------------
# Proyek inti berfokus pada tanaman melon hidroponik, namun kamera mampu
# mengenali berbagai jenis buah lain agar tidak salah melabeli buah lain sebagai melon.
JENIS_BUAH = {
    "melon": {"nama": "Melon (Cantaloupe / Honeydew / Rockmelon)", "en": "melon cantaloupe honeydew", "emoji": "🍈", "is_melon": True},
    "durian": {"nama": "Durian", "en": "durian fruit", "emoji": "🟡", "is_melon": False},
    "semangka": {"nama": "Semangka", "en": "watermelon fruit", "emoji": "🍉", "is_melon": False},
    "mangga": {"nama": "Mangga", "en": "mango fruit", "emoji": "🥭", "is_melon": False},
    "pisang": {"nama": "Pisang", "en": "banana fruit", "emoji": "🍌", "is_melon": False},
    "apel": {"nama": "Apel", "en": "apple fruit", "emoji": "🍎", "is_melon": False},
    "jeruk": {"nama": "Jeruk", "en": "orange citrus fruit", "emoji": "🍊", "is_melon": False},
    "lemon": {"nama": "Lemon / Jeruk Nipis", "en": "lemon or lime fruit", "emoji": "🍋", "is_melon": False},
    "anggur": {"nama": "Anggur", "en": "grapes fruit", "emoji": "🍇", "is_melon": False},
    "stroberi": {"nama": "Stroberi", "en": "strawberry fruit", "emoji": "🍓", "is_melon": False},
    "nanas": {"nama": "Nanas", "en": "pineapple fruit", "emoji": "🍍", "is_melon": False},
    "pepaya": {"nama": "Pepaya", "en": "papaya fruit", "emoji": "🧡", "is_melon": False},
    "alpukat": {"nama": "Alpukat", "en": "avocado fruit", "emoji": "🥑", "is_melon": False},
    "buah_naga": {"nama": "Buah Naga (Dragon Fruit)", "en": "dragon fruit pitaya", "emoji": "🐉", "is_melon": False},
    "rambutan": {"nama": "Rambutan", "en": "rambutan fruit", "emoji": "🔴", "is_melon": False},
    "manggis": {"nama": "Manggis", "en": "mangosteen fruit", "emoji": "🟣", "is_melon": False},
    "salak": {"nama": "Salak", "en": "salak snake fruit", "emoji": "🟤", "is_melon": False},
    "jambu_biji": {"nama": "Jambu Biji / Jambu Air", "en": "guava or water apple fruit", "emoji": "🍏", "is_melon": False},
    "kelapa": {"nama": "Kelapa", "en": "coconut fruit", "emoji": "🥥", "is_melon": False},
    "tomat": {"nama": "Tomat", "en": "tomato fruit", "emoji": "🍅", "is_melon": False},
    "cabai": {"nama": "Cabai", "en": "chili pepper fruit", "emoji": "🌶️", "is_melon": False},
    "mentimun": {"nama": "Mentimun / Timun", "en": "cucumber", "emoji": "🥒", "is_melon": False},
    "labu": {"nama": "Labu", "en": "pumpkin or squash", "emoji": "🎃", "is_melon": False},
    "pir": {"nama": "Pir", "en": "pear fruit", "emoji": "🍐", "is_melon": False},
    "kiwi": {"nama": "Kiwi", "en": "kiwi fruit", "emoji": "🥝", "is_melon": False},
    "persik": {"nama": "Persik (Peach)", "en": "peach fruit", "emoji": "🍑", "is_melon": False},
    "ceri": {"nama": "Ceri", "en": "cherry fruit", "emoji": "🍒", "is_melon": False},
    "delima": {"nama": "Delima", "en": "pomegranate fruit", "emoji": "❤️", "is_melon": False},
    "belimbing": {"nama": "Belimbing", "en": "starfruit carambola", "emoji": "⭐", "is_melon": False},
    "nangka": {"nama": "Nangka / Cempedak", "en": "jackfruit", "emoji": "🟡", "is_melon": False},
    "sirsak": {"nama": "Sirsak", "en": "soursop fruit", "emoji": "🟢", "is_melon": False},
    "sawo": {"nama": "Sawo", "en": "sapodilla fruit", "emoji": "🟤", "is_melon": False},
    "kelengkeng": {"nama": "Kelengkeng / Leci", "en": "longan or lychee fruit", "emoji": "⚪", "is_melon": False},
    "markisa": {"nama": "Markisa", "en": "passion fruit", "emoji": "🟣", "is_melon": False},
}

CLIP_OBJEK_PROMPTS = {
    "tanaman_melon": [
        "a photo of a young green melon seedling sprouting in rockwool or a nursery tray",
        "a photo of a hydroponic melon vine plant with green leaves climbing a string in a greenhouse",
        "a close-up photo of a green melon leaf or yellow melon flower on a vine",
        "a close-up agricultural photo of a cucurbit melon crop growing without ripe fruit",
    ],
    "melon": [
        "a photo of a whole or sliced cantaloupe muskmelon fruit with netted skin",
        "a photo of a green or yellow honeydew melon or rockmelon fruit",
        "a fresh netted melon fruit growing on a vine or freshly harvested",
    ],
    "durian": [
        "a photo of spiky thorny green or yellow durian fruits",
        "a close-up photo of whole durian fruit covered in sharp pyramid thorns",
    ],
    "semangka": [
        "a photo of a whole dark green or striped watermelon fruit",
        "a photo of fresh red sliced watermelon fruit",
    ],
    "mangga": [
        "a photo of fresh green, yellow, or red mango fruits",
        "a close-up photo of whole ripe mangoes",
    ],
    "pisang": [
        "a photo of yellow or green banana fruit bunch",
        "a close-up photo of ripe bananas",
    ],
    "apel": [
        "a photo of fresh red or green apple fruits",
        "a close-up photo of whole apples",
    ],
    "jeruk": [
        "a photo of fresh orange citrus fruits or mandarin tangerines",
        "a close-up photo of bright orange citrus fruit",
    ],
    "lemon": [
        "a photo of bright yellow lemon or green lime citrus fruits",
    ],
    "anggur": [
        "a photo of a bunch of purple, red, or green grapes",
    ],
    "stroberi": [
        "a photo of fresh red strawberry fruits with small seeds",
    ],
    "nanas": [
        "a photo of a pineapple fruit with spiky green crown leaves and rough diamond skin",
    ],
    "pepaya": [
        "a photo of a ripe yellow-orange or green papaya fruit",
    ],
    "alpukat": [
        "a photo of green or dark purple-brown avocado fruit",
    ],
    "buah_naga": [
        "a photo of bright pink red dragon fruit pitaya with green scales",
    ],
    "rambutan": [
        "a photo of red or yellow hairy rambutan fruits",
    ],
    "manggis": [
        "a photo of dark purple mangosteen fruit with green calyx",
    ],
    "salak": [
        "a photo of brown scaly salak snake fruit",
    ],
    "jambu_biji": [
        "a photo of green or pink guava fruit or glossy red water apple",
    ],
    "kelapa": [
        "a photo of whole green or brown coconut fruits",
    ],
    "tomat": [
        "a photo of fresh red or green tomato fruits",
    ],
    "cabai": [
        "a photo of red or green chili peppers",
    ],
    "mentimun": [
        "a photo of long green cucumber vegetable fruits",
    ],
    "labu": [
        "a photo of orange or green pumpkin or squash fruit",
    ],
    "pir": [
        "a photo of fresh green or yellow pear fruit",
    ],
    "kiwi": [
        "a photo of brown fuzzy kiwi fruit whole or sliced green inside",
    ],
    "persik": [
        "a photo of fresh fuzzy peach or nectarine fruit",
    ],
    "ceri": [
        "a photo of small glossy red cherry fruits with stems",
    ],
    "delima": [
        "a photo of red pomegranate fruit whole or opened showing ruby seeds",
    ],
    "belimbing": [
        "a photo of yellow-green ridged starfruit carambola",
    ],
    "nangka": [
        "a photo of a huge green bumpy jackfruit fruit",
    ],
    "sirsak": [
        "a photo of a green bumpy soft-spined soursop fruit",
    ],
    "sawo": [
        "a photo of brown oval sapodilla sawo fruit",
    ],
    "kelengkeng": [
        "a photo of round light-brown longan or red lychee fruits in a cluster",
    ],
    "markisa": [
        "a photo of round purple or yellow passion fruit",
    ],
    "tanaman_lain": [
        "a photo of a potted cactus, succulent, orchid, rose, or ornamental flower",
        "a photo of outdoor palm trees, pine trees, grass lawn, or fern houseplant",
    ],
    "bukan_tanaman": [
        "a photo of a human face, portrait, or person indoors",
        "a photo of an indoor room, wall, ceiling, desk, chair, or furniture",
        "a photo of a computer screen, smartphone, keyboard, paper document, or text",
        "a photo of random household objects, clothes, hands, or empty background with no fruit or plants",
        "a blurry dark blank image with no plants or fruit",
    ],
}

CLIP_GATE_PROMPTS = {
    "tanaman_melon": CLIP_OBJEK_PROMPTS["tanaman_melon"] + CLIP_OBJEK_PROMPTS["melon"],
    "bukan_tanaman": CLIP_OBJEK_PROMPTS["bukan_tanaman"],
}


def nama_objek(key: str) -> str:
    if key == "tanaman_melon":
        return "🌱 Tanaman / Bibit / Daun Melon"
    if key == "tanaman_lain":
        return "🪴 Tanaman Non-Melon"
    if key == "bukan_tanaman":
        return "❌ Bukan Tanaman / Bukan Buah"
    info = JENIS_BUAH.get(key)
    if info:
        return f"{info['emoji']} {info['nama']}"
    return key.replace("_", " ").title()


def nama_kelas(task: str, key: str) -> str:
    info = CLASSES.get(task, {}).get(key)
    if info is None:
        return key.replace("_", " ").title()
    return f"{info['emoji']} {info['nama']}"
