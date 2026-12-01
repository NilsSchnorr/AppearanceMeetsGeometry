# P2 – Fugenläufe: Zusammenfassung

Automatisch erzeugt am 01.12.2026 16:25. Vergleich mit dem veröffentlichten 7-Kanal-Modell. In Klammern die Differenz; ▲/▼ = besser/schlechter jenseits der Rauschgrenze von 0,02. Alle Werte über alle vier Testmauern (AllWalls). Vorläufig, nicht interpretiert.

## Je Lauf (Mittel über die fertigen Läufe)

| Variante | Läufe | Stein-IoU | Fugen-IoU | Fugen-Precision | Fugen-Recall | allein | verschmolzen | zerfallen | Flächenabw. |
|---|---|---|---|---|---|---|---|---|---|
| Paper-Modell | 5 | 0,567 | 0,482 | 0,616 | 0,691 | 0,620 | 0,326 | 0,020 | 0,025 |
| p2_gapwins | 5 | 0,567 (-0,001) | 0,502 (+0,019) | 0,602 (-0,015) | 0,752 (+0,061▲) | 0,704 (+0,084▲) | 0,234 (-0,092▲) | 0,023 (+0,003) | 0,026 (+0,002) |
| p2_gapwins_bgw3 | 5 | 0,573 (+0,005) | 0,491 (+0,009) | 0,579 (-0,038▼) | 0,766 (+0,075▲) | 0,726 (+0,106▲) | 0,206 (-0,120▲) | 0,027 (+0,007) | 0,035 (+0,010) |
| p2_gapwins_bgw5 | 5 | 0,570 (+0,003) | 0,489 (+0,007) | 0,569 (-0,047▼) | 0,777 (+0,086▲) | 0,735 (+0,116▲) | 0,186 (-0,140▲) | 0,028 (+0,008) | 0,039 (+0,015) |
| p2_gapwins_wmap | 5 | 0,464 (-0,104▼) | 0,397 (-0,085▼) | 0,458 (-0,158▼) | 0,631 (-0,060▼) | 0,635 (+0,015) | 0,105 (-0,222▲) | 0,025 (+0,005) | 0,227 (+0,202▼) |
| p2_gapwins_tversky | 5 | 0,552 (-0,015) | 0,490 (+0,008) | 0,576 (-0,040▼) | 0,768 (+0,077▲) | 0,726 (+0,106▲) | 0,203 (-0,124▲) | 0,026 (+0,006) | 0,036 (+0,011) |
| p2_gapwins_focal | 5 | 0,563 (-0,005) | 0,505 (+0,022▲) | 0,612 (-0,004) | 0,743 (+0,052▲) | 0,633 (+0,014) | 0,313 (-0,014) | 0,021 (+0,001) | 0,025 (-0,000) |
| p2_gapwins_cldice | 5 | 0,594 (+0,027▲) | 0,528 (+0,046▲) | 0,641 (+0,024▲) | 0,750 (+0,059▲) | 0,767 (+0,147▲) | 0,179 (-0,148▲) | 0,023 (+0,003) | 0,023 (-0,002) |
| p2_bgw3 | 5 | 0,568 (+0,001) | 0,488 (+0,006) | 0,597 (-0,020) | 0,728 (+0,037▲) | 0,694 (+0,075▲) | 0,235 (-0,091▲) | 0,027 (+0,007) | 0,030 (+0,005) |
| p2_bgw5 | 5 | 0,568 (+0,001) | 0,487 (+0,004) | 0,593 (-0,024▼) | 0,731 (+0,040▲) | 0,710 (+0,090▲) | 0,220 (-0,107▲) | 0,026 (+0,006) | 0,034 (+0,009) |
| p2_wmap | 5 | 0,575 (+0,008) | 0,494 (+0,012) | 0,595 (-0,021▼) | 0,745 (+0,054▲) | 0,768 (+0,148▲) | 0,160 (-0,167▲) | 0,029 (+0,009) | 0,029 (+0,005) |
| p2_tversky | 5 | 0,551 (-0,016) | 0,483 (+0,001) | 0,596 (-0,021▼) | 0,719 (+0,028▲) | 0,629 (+0,009) | 0,313 (-0,013) | 0,024 (+0,004) | 0,029 (+0,004) |
| p2_focal | 5 | 0,564 (-0,003) | 0,491 (+0,008) | 0,635 (+0,019) | 0,684 (-0,007) | 0,505 (-0,115▼) | 0,444 (+0,118▼) | 0,020 (-0,000) | 0,019 (-0,006) |
| p2_cldice | 5 | 0,581 (+0,013) | 0,507 (+0,024▲) | 0,656 (+0,040▲) | 0,690 (-0,001) | 0,753 (+0,133▲) | 0,189 (-0,137▲) | 0,024 (+0,004) | 0,017 (-0,008) |
| p2_gapwins_cldice_s15 | 5 | 0,584 (+0,017) | 0,529 (+0,046▲) | 0,642 (+0,026▲) | 0,749 (+0,058▲) | 0,781 (+0,161▲) | 0,165 (-0,161▲) | 0,020 (+0,000) | 0,026 (+0,001) |
| p2_gapwins_cldice_s20 | 5 | 0,576 (+0,009) | 0,525 (+0,042▲) | 0,635 (+0,019) | 0,752 (+0,061▲) | 0,786 (+0,166▲) | 0,159 (-0,167▲) | 0,024 (+0,004) | 0,029 (+0,004) |

Kurz (je Lauf):

- Stein und Fuge zugleich besser: p2_gapwins_cldice
- Fuge besser, Stein nicht schlechter: p2_gapwins_focal, p2_cldice, p2_gapwins_cldice_s15, p2_gapwins_cldice_s20
- Mehr Steine allein, ohne mehr Zerfallen: p2_gapwins, p2_gapwins_bgw3, p2_gapwins_bgw5, p2_gapwins_tversky, p2_gapwins_cldice, p2_bgw3, p2_bgw5, p2_wmap, p2_cldice, p2_gapwins_cldice_s15, p2_gapwins_cldice_s20
- Stein-IoU schlechter: p2_gapwins_wmap
- Mehr zerfallene Steine: keine
- Höchste Fugen-IoU: p2_gapwins_cldice_s15 (0,529)
- Höchste Anteil Steine allein: p2_gapwins_cldice_s20 (0,786)
- Höchste Stein-IoU: p2_gapwins_cldice (0,594)

## Ensembles (Mittel der Softmax über die Läufe)

| Variante | Stein-IoU | Fugen-IoU | Fugen-Precision | Fugen-Recall | allein | verschmolzen | zerfallen | Flächenabw. |
|---|---|---|---|---|---|---|---|---|
| Paper-Modell | 0,583 | 0,510 | 0,654 | 0,698 | 0,647 | 0,299 | 0,018 | 0,019 |
| p2_gapwins | 0,586 (+0,003) | 0,525 (+0,015) | 0,631 (-0,022▼) | 0,756 (+0,058▲) | 0,713 (+0,066▲) | 0,226 (-0,072▲) | 0,021 (+0,003) | 0,023 (+0,003) |
| p2_gapwins_bgw3 | 0,591 (+0,008) | 0,515 (+0,006) | 0,605 (-0,048▼) | 0,776 (+0,078▲) | 0,745 (+0,098▲) | 0,189 (-0,110▲) | 0,020 (+0,002) | 0,030 (+0,011) |
| p2_gapwins_bgw5 | 0,585 (+0,002) | 0,508 (-0,002) | 0,592 (-0,062▼) | 0,782 (+0,084▲) | 0,759 (+0,112▲) | 0,161 (-0,137▲) | 0,027 (+0,009) | 0,036 (+0,016) |
| p2_gapwins_wmap | 0,000 (-0,583▼) | 0,000 (-0,510▼) | 0,000 (-0,654▼) | 0,000 (-0,698▼) | 0,000 (-0,647▼) | 0,000 (-0,299▲) | 0,000 (-0,018) | 1,000 (+0,981▼) |
| p2_gapwins_tversky | 0,571 (-0,012) | 0,513 (+0,003) | 0,602 (-0,052▼) | 0,777 (+0,079▲) | 0,741 (+0,094▲) | 0,184 (-0,115▲) | 0,030 (+0,012) | 0,031 (+0,011) |
| p2_gapwins_focal | 0,575 (-0,008) | 0,526 (+0,017) | 0,638 (-0,016) | 0,751 (+0,053▲) | 0,677 (+0,030▲) | 0,265 (-0,033▲) | 0,023 (+0,005) | 0,021 (+0,002) |
| p2_gapwins_cldice | 0,610 (+0,027▲) | 0,548 (+0,038▲) | 0,662 (+0,008) | 0,761 (+0,063▲) | 0,787 (+0,140▲) | 0,164 (-0,134▲) | 0,018 (+0,000) | 0,018 (-0,001) |
| p2_bgw3 | 0,586 (+0,003) | 0,506 (-0,003) | 0,622 (-0,032▼) | 0,732 (+0,034▲) | 0,721 (+0,074▲) | 0,216 (-0,083▲) | 0,018 (+0,000) | 0,026 (+0,007) |
| p2_bgw5 | 0,586 (+0,003) | 0,508 (-0,002) | 0,620 (-0,034▼) | 0,738 (+0,040▲) | 0,730 (+0,083▲) | 0,190 (-0,109▲) | 0,024 (+0,006) | 0,029 (+0,010) |
| p2_wmap | 0,587 (+0,003) | 0,514 (+0,004) | 0,619 (-0,034▼) | 0,750 (+0,052▲) | 0,763 (+0,116▲) | 0,166 (-0,133▲) | 0,030 (+0,012) | 0,025 (+0,005) |
| p2_tversky | 0,569 (-0,014) | 0,510 (+0,000) | 0,629 (-0,025▼) | 0,729 (+0,031▲) | 0,676 (+0,029▲) | 0,268 (-0,030▲) | 0,021 (+0,003) | 0,024 (+0,004) |
| p2_focal | 0,583 (+0,000) | 0,517 (+0,008) | 0,669 (+0,015) | 0,696 (-0,002) | 0,569 (-0,078▼) | 0,377 (+0,078▼) | 0,020 (+0,002) | 0,014 (-0,006) |
| p2_cldice | 0,594 (+0,011) | 0,527 (+0,017) | 0,680 (+0,027▲) | 0,700 (+0,002) | 0,756 (+0,109▲) | 0,179 (-0,119▲) | 0,026 (+0,008) | 0,013 (-0,007) |
| p2_gapwins_cldice_s15 | 0,600 (+0,017) | 0,544 (+0,034▲) | 0,659 (+0,006) | 0,756 (+0,058▲) | 0,802 (+0,155▲) | 0,143 (-0,155▲) | 0,020 (+0,002) | 0,021 (+0,002) |
| p2_gapwins_cldice_s20 | 0,593 (+0,009) | 0,546 (+0,036▲) | 0,661 (+0,007) | 0,758 (+0,060▲) | 0,790 (+0,143▲) | 0,151 (-0,148▲) | 0,024 (+0,006) | 0,023 (+0,004) |

Kurz (Ensembles):

- Stein und Fuge zugleich besser: p2_gapwins_cldice
- Fuge besser, Stein nicht schlechter: p2_gapwins_cldice_s15, p2_gapwins_cldice_s20
- Mehr Steine allein, ohne mehr Zerfallen: p2_gapwins, p2_gapwins_bgw3, p2_gapwins_bgw5, p2_gapwins_tversky, p2_gapwins_focal, p2_gapwins_cldice, p2_bgw3, p2_bgw5, p2_wmap, p2_tversky, p2_cldice, p2_gapwins_cldice_s15, p2_gapwins_cldice_s20
- Stein-IoU schlechter: p2_gapwins_wmap
- Mehr zerfallene Steine: keine
- Höchste Fugen-IoU: p2_gapwins_cldice (0,548)
- Höchste Anteil Steine allein: p2_gapwins_cldice_s15 (0,802)
- Höchste Stein-IoU: p2_gapwins_cldice (0,610)

## Lesehilfe

- **Stein-IoU**: mittlere IoU der Steinklassen in der ROI (wie im Paper).
- **Fugen-IoU, -Precision, -Recall**: Fugenpixel in der ROI (Closing r = 45), wie `gapmetrics.py`.
- **allein / verschmolzen / zerfallen**: GT-Steine = Flächen der Maske ab 100 px, Komponenten der Vorhersage mit 8er-Nachbarschaft, ohne Klassen. Eine Komponente zählt für einen Stein, wenn sie mindestens 10 % von ihm bedeckt. 4er und Polygone stehen in `p2_variants.csv`.
- **Flächenabw.**: Betrag von (vorhergesagte Steinfläche in der ROI / GT-Steinfläche − 1); 0 = gleich groß.
- Paper-Modell je Lauf = `v2_yaw_correction-epsV1` 7ch, Läufe 1–5; Ensemble = `v2_baseline_ens`.
