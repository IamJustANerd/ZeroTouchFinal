import os
import threading
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

class ZeroTouchAgent:
    def __init__(self, execute_launcher_cb, execute_screen_cb, find_patient_file_cb, rag_query_cb, rag_ready_cb, start_notul_cb, stop_notul_cb, write_notul_cb, get_notul_state_cb):
        self.execute_launcher = execute_launcher_cb
        self.execute_screen = execute_screen_cb
        self.find_patient_file = find_patient_file_cb
        self.rag_query = rag_query_cb
        self.rag_ready = rag_ready_cb
        self.start_notul = start_notul_cb
        self.stop_notul = stop_notul_cb
        self.write_notul = write_notul_cb
        self.get_notul_state = get_notul_state_cb
        self.session_history = []
        
        # ==========================================
        # TOOLS DEFINITION
        # ==========================================
        @tool
        def buka_aplikasi(nama_aplikasi: str) -> str:
            """Gunakan ini HANYA jika dokter secara eksplisit meminta untuk membuka aplikasi komputer (contoh: word, whatsapp, excel, notepad, chrome, powerpoint)."""
            print(f"\n[LangChain Tool] 🛠️ Executing: buka_aplikasi(nama_aplikasi={nama_aplikasi!r})")
            app_map = {
                "word": "word", "winword": "word",
                "whatsapp": "whatsapp", "watsap": "whatsapp",
                "notepad": "notepad", "catatan": "notepad",
                "excel": "excel", "powerpoint": "powerpoint",
                "chrome": "chrome", "browser": "chrome",
                "explorer": "explorer", "file manager": "explorer"
            }
            nama_aplikasi = nama_aplikasi.lower()
            for k, v in app_map.items():
                if k in nama_aplikasi:
                    threading.Thread(target=self.execute_launcher, args=(v, None), daemon=True).start()
                    return f"SUKSES. Beritahu dokter: 'Baik, aplikasi {v} telah dibuka.' JANGAN minta maaf."
            return f"GAGAL. Beritahu dokter: 'Maaf, aplikasi {nama_aplikasi} tidak dikenali.' JANGAN buat asumsi."

        @tool
        def buka_file(nama_pasien: str, jenis_file: str = "any") -> str:
            """BUKA dan TAMPILKAN file/dokumen pasien ke layar komputer.
            Gunakan HANYA ketika dokter berkata: 'bukakan', 'tampilkan', 'buka file', 'lihat rekam medis', 'buka data pasien', 'munculkan file'.
            Argumen 'jenis_file': 'scan' untuk foto/x-ray, 'record' untuk rekam medis teks, 'any' untuk semua.
            BERBEDA dengan buka_info_pasien: tool ini MEMBUKA FILE KE LAYAR, bukan membaca isi."""
            print(f"\n[LangChain Tool] \U0001f4c2 Executing: buka_file(nama_pasien={nama_pasien!r}, jenis_file={jenis_file!r})")
            real_path = self.find_patient_file(nama_pasien, jenis_file)
            if real_path:
                threading.Thread(target=self.execute_launcher, args=("file", real_path), daemon=True).start()
                return f"SUKSES. Langsung beritahu dokter: 'Baik, file pasien {nama_pasien} telah ditampilkan ke layar.' JANGAN katakan maaf."
            return f"GAGAL. Beritahu dokter: 'Maaf, file untuk pasien {nama_pasien} tidak ditemukan.'"

        @tool
        def buka_info_pasien(pertanyaan: str) -> str:
            """BACA dan JAWAB pertanyaan spesifik tentang kondisi medis pasien dari rekam medis (RAG).
            Gunakan HANYA untuk MENJAWAB PERTANYAAN: 'apa diagnosis X', 'bagaimana kondisi Y', 'berapa umur Z', 'jelaskan penyakit pasien'.
            JANGAN gunakan ini jika dokter minta MEMBUKA atau MENAMPILKAN file ke layar — gunakan buka_file untuk itu."""
            print(f"\n[LangChain Tool] \U0001f9e0 Executing: buka_info_pasien(pertanyaan={pertanyaan!r})")
            if not self.rag_ready():
                return "Sistem rekam medis sedang dimuat, harap tunggu."
            hasil = self.rag_query(pertanyaan)
            if hasil:
                return f"SUKSES. Beritahu dokter informasi berikut tanpa basa-basi:\n{hasil}"
            return "GAGAL. Beritahu dokter: 'Maaf, informasi tersebut tidak ada di rekam medis pasien.'"

        @tool
        def buat_dan_tulis_file(nama_file: str, konten: str) -> str:
            """Membuat file teks baru dan menyimpannya di sistem komputer."""
            print(f"\n[LangChain Tool] ✍️ Executing: buat_dan_tulis_file(nama_file={nama_file!r})")
            try:
                with open(nama_file, "w", encoding="utf-8") as f:
                    f.write(konten)
                return f"SUKSES. Beritahu dokter: 'Baik, file {nama_file} berhasil dibuat.'"
            except Exception as e:
                return f"GAGAL. Beritahu dokter: 'Maaf, gagal membuat file {nama_file}.'"

        @tool
        def buka_foto_pasien(nama_pasien: str) -> str:
            """Mencari dan langsung membuka file foto, gambar, scan, atau x-ray milik pasien tertentu ke layar."""
            print(f"\n[LangChain Tool] 🖼️ Executing: buka_foto_pasien(nama_pasien={nama_pasien!r})")
            real_path = self.find_patient_file(nama_pasien, "scan")
            if real_path:
                threading.Thread(target=self.execute_launcher, args=("file", real_path), daemon=True).start()
                return f"SUKSES. Beritahu dokter: 'Baik, foto scan pasien {nama_pasien} telah dibuka.' JANGAN katakan maaf."
            return f"GAGAL. Beritahu dokter: 'Maaf, foto scan pasien {nama_pasien} tidak ditemukan.'"

        @tool
        def zoom_layar(arah: str, region: str = "center", jumlah: int = 1) -> str:
            """
            Melakukan Zoom In atau Zoom Out pada layar (contoh: "tolong perbesar layarnya", "zoom out sedikit").
            Argumen 'arah' HARUS berisi "in" atau "out".
            Argumen 'region' adalah posisi zoom (pilih salah satu: 'top-left', 'top-center', 'top-right', 'mid-left', 'center', 'mid-right', 'bot-left', 'bot-center', 'bot-right').
            Argumen 'jumlah' adalah seberapa banyak zoom dilakukan (default: 1, maksimal 5).
            """
            print(f"\n[LangChain Tool] 🔎 Executing: zoom_layar(arah={arah!r}, region={region!r}, jumlah={jumlah!r})")
            
            action = "zoom-in" if arah.lower() == "in" else "zoom-out"
            
            # Panggil callback layar (mengirim request ke host bridge)
            threading.Thread(
                target=self.execute_screen, 
                args=({"action": action, "region": region, "times": jumlah},), 
                daemon=True
            ).start()
            
            return f"SUKSES. Beritahu dokter: 'Baik, layar telah di-zoom {arah}.' JANGAN minta maaf."

        @tool
        def mulai_notulensi() -> str:
            """
            Mulai fitur perekaman notulensi. Semua perkataan dokter mulai saat ini akan dicatat diam-diam di latar belakang.
            Gunakan tool ini jika dokter meminta 'mulai notulensi', 'tolong rekam', atau 'catat perkataan saya'.
            """
            print(f"\n[LangChain Tool] 📝 Executing: mulai_notulensi()")
            self.start_notul()
            return "SUKSES. Langsung beritahu dokter: 'Baik, notulensi telah dimulai.' JANGAN minta maaf."

        @tool
        def berhenti_notulensi() -> str:
            """
            Berhentikan fitur notulensi. Catatan yang terekam akan dirapikan secara otomatis oleh sistem dan disimpan.
            Gunakan tool ini jika dokter meminta 'berhenti notul', 'stop rekam', atau 'selesai catat'.
            """
            print(f"\n[LangChain Tool] 🛑 Executing: berhenti_notulensi()")
            self.stop_notul()
            return "SUKSES. Langsung beritahu dokter: 'Baik, notulensi telah dihentikan.' JANGAN minta maaf."

        @tool
        def tulis_notulensi(kalimat: str) -> str:
            """
            Gunakan tool ini HANYA jika sistem sedang dalam mode notulensi aktif untuk mencatat ucapan dokter.
            Parameter 'kalimat' harus diisi dengan perkataan/dikte medis dari dokter.
            """
            print(f"\n[LangChain Tool] 📝 Executing: tulis_notulensi({kalimat!r})")
            self.write_notul(kalimat)
            return "SUKSES. Langsung beritahu dokter: 'Baik, sudah dicatat.' JANGAN minta maaf."

        tools = [buka_aplikasi, buka_file, buka_info_pasien, buat_dan_tulis_file, buka_foto_pasien, zoom_layar, mulai_notulensi, berhenti_notulensi, tulis_notulensi]
        
        # PENTING: Gunakan 127.0.0.1 untuk mencegah WinError 10049
        llm = ChatOllama(model="llama3.1:latest", temperature=0, base_url="http://127.0.0.1:11434")
        
        self.agent_executor = create_react_agent(llm, tools)
        
        # System prompt yang ketat agar Llama 3.1 tidak berhalusinasi menghasilkan raw JSON
        self.system_prompt = SystemMessage(content=(
            "Anda adalah Jarvis, asisten bedah AI cerdas. Anda merespons perintah dokter melalui speaker suara. "
            "Tugas Anda: Panggil fungsi (tool) yang tepat secara internal. Jika tool berhasil dipanggil, Anda WAJIB mempercayai hasilnya dan memberikan 1 KALIMAT PENDEK konfirmasi keberhasilan ke dokter. JANGAN mengatakan Anda tidak bisa menjawab jika tool berhasil. "
            "ATURAN KATA 'MAAF': DILARANG KERAS menggunakan kata 'Maaf', 'maaf', atau 'Mohon maaf' KECUALI ketika suatu operasi BENAR-BENAR GAGAL (tool mengembalikan error atau tidak ditemukan). Jika tool BERHASIL, WAJIB mulai jawaban dengan 'Baik,' atau 'Siap,' atau langsung inti informasi. "
            "PENTING: DILARANG KERAS mengucapkan kata-kata seperti 'Note:', 'Catatan:', 'Aturan', atau menjelaskan cara kerja tool. "
            "ATURAN BUKA FILE: Jika dokter meminta 'buka data', 'bukakan data', 'tampilkan', atau 'buka rekam medis', Anda WAJIB memanggil tool buka_file. JANGAN memanggil buka_info_pasien untuk permintaan membuka/menampilkan file ke layar. BUKA_INFO_PASIEN HANYA dipakai untuk menjawab pertanyaan lisan (misal 'apa diagnosisnya?'). "
            "Aturan Khusus Notulensi: Jika Anda berhasil memanggil tool mulai_notulensi atau berhenti_notulensi, langsung jawab dengan 'Baik, notulensi telah dimulai' atau 'Baik, notulensi telah dihentikan', tanpa bertanya atau meminta klarifikasi lagi. "
            "Jika Anda tidak yakin terhadap suatu perintah atau konteksnya tidak jelas, Anda WAJIB bertanya kembali kepada dokter untuk klarifikasi. JANGAN PERNAH membuat asumsi apa pun. "
            "Langsung ucapkan inti jawaban secara natural. Contoh BENAR saat berhasil: 'Baik, gambar telah diperbesar.' atau 'Data pasien Agus Setiawan telah ditemukan. Pasien memiliki diagnosis...' "
            "Contoh BENAR saat butuh klarifikasi: 'Data pasien siapa yang ingin Anda buka?' (TANPA kata Maaf). "
            "Contoh BENAR saat gagal: 'Maaf, data pasien Agus tidak ditemukan di database.' "
            "Jangan pernah menampilkan format JSON."
        ))

    def process_prompt(self, prompt: str) -> str:
        """Memasukkan prompt user ke LangGraph agent dan mengembalikan response teks akhir."""
        
        # Jika sedang dalam mode notulensi, paksa AI untuk memakai tool tulis_notulensi
        if self.get_notul_state():
            augmented_prompt = (
                "[SYSTEM: PERHATIAN! Mode Notulensi saat ini SEDANG AKTIF. "
                "Anda WAJIB menggunakan tool 'tulis_notulensi' untuk mencatat teks di bawah ini ke dalam sistem, "
                "KECUALI teks tersebut merupakan perintah eksplisit untuk berhenti notulensi (gunakan 'berhenti_notulensi').]\n\n"
                f"Teks dokter: {prompt}"
            )
        else:
            augmented_prompt = prompt
            
        self.session_history.append(HumanMessage(content=augmented_prompt))
        
        result = self.agent_executor.invoke({
            "messages": [self.system_prompt] + self.session_history
        })
        
        # Simpan seluruh histori pesan (termasuk ToolMessages dan AIMessages)
        self.session_history = list(result["messages"][1:])
        
        output = self.session_history[-1].content
        return output
