"""FunctionGemma için sentetik diyalog üretimi (Rol A, H3'te başlar).

Ekibin GPU'sunda daha büyük açık bir modelle: (bağlam JSON'ları + kullanıcı serbest metni) → beklenen araç çağrıları.
Örnek serbest metinler: "yarısını yedim", "üstüne yoğurt ekledim", "bunu dün akşam yedim", "bu mercimek değil ezogelin".
Araç listesi: contracts/tools.json. Çıktı: data/processed/agent_dialogs_{train,test}.jsonl
Test seti üretimden ÖNCE ayrılmalı ve elle gözden geçirilmeli (araç çağrısı doğruluğu metriği buna dayanıyor).
"""


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
