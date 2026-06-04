Bir önceki kodun güncellenmiş versiyonu.
Değişiklikler:
1. Piyasanın farklı saatlerindeki aktivite miktarını daha iyi simule edebilmesi için adaptif bekleme.

not: Predictor'un SPEED_MULTIPLIER parametresi arttırılsa daha gerçekçi (ve maalesef daha kötü) sonuçlar çıkabilir.
Estimator her ne kadar python'da bir miktar hızlı çalışsa da gerçekte parametre tahminini yapma yöntemine 
göre çok ciddi bekleme sorunları yaşayabiliriz. SPEED_MULTIPLIER bunu simule etmek için var.

2. Beta parametresinin de artık optimize edilmesi.

3. Parametre optimizasyonunu hızlandırmak için bir önceki parametre değerlerinin referans olarak kullanılması.

4. Gözden kaçmış olan 10:00-18:00 zaman sınırlamasının eklenmesi.

not2: Paperdaki smoothing average ile midprice'ın hareketini tanımlayınca nedense STAY sayısı 0 olarak çıktı.
O konuyu tam olarak çözemedim. 

not3: Anlık olarak model günde az bir miktar para kaybediyor gibi.