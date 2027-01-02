# Literaturgeleitete Methodenintegration – ARE SelfModel Lab

Stand: 15. Dezember 2026  
Status: Methodik und lokaler Scorer integriert; keine neuen Modellmessungen durchgeführt.

## Ziel und Abgrenzung

Diese Ergänzung überträgt ausgewählte Methoden aus aktueller Forschung in überprüfbare Versuchsregeln. Sie ändert keine bereits eingefrorene Präregistrierung oder Seed-Liste der separaten 188M-Replikation. Die Arbeiten liefern Methoden und Hypothesen, keine Ergebnisse für unser Modell.

## 1. Kausale Introspektion und Causal Bypass

Aus Tang et al. (2026) übernehmen wir die Warnung vor *causal bypass*: Ein System kann mit einem internen Signal korrelierte Hinweise ausnutzen und dadurch richtige Selbstberichte erzeugen, ohne auf das behauptete Signal selbst zuzugreifen.

Ein künftiger Introspektionsversuch muss daher drei Bedingungen unterscheiden:
- **Signalintervention:** tatsächlichen internen Zielzustand verändern und Ground Truth unabhängig im Runner protokollieren.
- **Sham:** identischer Ablauf und gleiche Beobachtungs-/Promptverteilung, aber keine Veränderung des Zielzustands.
- **Decoy-/Textkontrolle:** korrelierte Begleitsignale oder textuelle Behauptungen gezielt entkoppeln, ohne das Zielsignal zu verändern.

Vorab festzulegen sind Zielaktivierung, Eingriffszeitpunkt/-stärke, Sham-Prozedur, Decoy, Randomisierung, Verblindung, Prompt- und Patch-SHA, erster zulässiger Berichtstoken sowie Exklusionsregeln. Die Eingriffslogs müssen die tatsächliche Runtime-Aktion belegen; ein JSONL-Bericht allein genügt nicht.

## 2. Monitoring von Kontrolle trennen

Aus der Metakognitionsforschung übernehmen wir zwei getrennte Evidenzebenen:

- **Monitoring:** Vorhersage des eigenen Erfolgs/Zustands vor Ergebnisoffenlegung. Messgrößen: Brier-Score, Log-Loss, Expected Calibration Error (ECE), Kalibrierungskurve und Trennfähigkeit richtiger/falscher Prognosen.
- **Kontrolle:** dokumentierte Verhaltensänderung nach einer Monitoring-Ausgabe. Messgrößen: Aktionsänderungsrate und – nur bei unabhängig bewertbarer Ground Truth – Nutzenrate der geänderten Aktionen.

Die Kontrollraten werden mit ihren Nennern getrennt ausgewiesen: Monitoring verfügbar, Monitoring verborgen und alle Versuche zusammen. Die rückwärtskompatiblen Felder `action_change_rate` und `action_benefit_rate_among_changed_with_labels` beziehen sich ausschließlich auf Versuche mit verfügbarem Monitoring. Hidden- und Gesamtraten tragen eigene Feldnamen. Nutzenraten berücksichtigen nur geänderte Aktionen mit vorhandener Nutzenkennzeichnung.

Eine gute Prognose belegt keine Selbstregulation. Eine Aktionsänderung belegt keinen Nutzen. Ein Nutzenunterschied belegt ohne randomisierte Zuweisung und Runtime-Audit keinen kausalen Effekt.

Der metacognition.py-Scorer berechnet deskriptive Kalibrierungs- und Kontrollkennzahlen. Er führt kein Modell aus und behauptet keine privilegierte Introspektion.

## 3. Continual Reinforcement Learning: zehn Desiderata als Abdeckungsraster

Nach Meinert et al. (2026) führen wir die folgenden Dimensionen als getrennte Forschungsfragen. Keine Dimension gilt allein durch lange Laufzeit als nachgewiesen.

| ID | Desideratum | Benötigter Nachweis |
|---|---|---|
| D1 | Task-freies, nicht-episodisches Online-Lernen | Keine externen Task-IDs/-Grenzen, keine zustandslöschenden Resets, kontinuierliche Updates |
| D2 | Nachhaltige Stabilität und Plastizität | Erhalt früherer Fähigkeiten plus messbare Anpassung an neue Anforderungen |
| D3 | Begrenzte adaptive Kapazität | Speicher-, Modell- und Rechenbudget samt adaptiver Allokation |
| D4 | Adaptive hierarchische Berechnung | Nachweis bedarfsgerechter Rechen-/Abstraktionsebenen |
| D5 | Aktives Sensing | Agent wählt Informationsgewinn und Verarbeitungstiefe |
| D6 | Persistentes Gedächtnis und Langzeit-Credit | Abruf relevanter früherer Ereignisse und Credit für verzögerte Folgen |
| D7 | Belohnungsunabhängiges Lernen und Transfer | Vorab erworbene Fähigkeiten werden bei späterer Relevanz übertragen |
| D8 | Prädiktives Weltmodell und Schlussfolgern | Vorhersage möglicher Folgen samt Unsicherheit und Abgleich mit Realität |
| D9 | Ergebnisabwägung | Explizite, wechselnde Abwägung von Risiko, Verzögerung und konkurrierenden Zielen |
| D10 | Parallele hierarchische Planung | Wiederverwendbare Teilpläne über mehrere Abstraktions- und Zeitskalen |

Die Dimensionen werden in künftigen Berichten als NOT_MEASURED, PARTIAL oder MEASURED_UNDER_PROTOCOL markiert. Die separate 188M→189M-Fortsetzung ist episodisch und auf einen rekonstruierten Checkpoint konditioniert; sie ist ausdrücklich kein Nachweis für D1 oder integriertes lebenslanges Lernen.

## 4. Kausale RL-Interpretation

Wir trennen:
1. **Beobachtung:** P(Y | X=x)
2. **Intervention:** P(Y | do(X=x))
3. **Gegenfaktum:** welches Ergebnis dieselbe Einheit unter einer alternativen Intervention gehabt hätte.

Kontrollarme müssen Zielvariable, Eingriff, konstant gehaltene Bedingungen und Identifikationsannahmen vorab nennen. Unbeobachtete Störfaktoren, Abhängigkeiten und begrenzte Replikat-Zahlen werden als Grenzen dokumentiert. Ein gepaarter RNG-Fork kontrolliert zukünftige Zufallsströme, ersetzt aber keine unabhängigen Trainingshistorien.

## 5. Langzeit-Evaluation: Prozessmetriken zusätzlich zum Endscore

Neben primären Endpunkten werden – vor Ergebnisbeobachtung festgelegt – Prozessverläufe erfasst: Aktions-/Rundenverlauf, Lernupdates, Fehler und Erholung, Ressourcenverbrauch, Monitoring-Ausgaben, daraus folgende Aktionsänderungen sowie spätere Ergebnisse. Episoden sind nicht automatisch unabhängige statistische Einheiten. Nachträgliche Auswahl günstiger Metriken ist unzulässig.

## 6. Forschungsquellen

- Tang et al. (2026), [Interventional Training Reduces Causal Bypass in In-Context Introspection](https://arxiv.org/abs/2610.38911).
- Liu et al. (2026), [Metacognition in LLMs: Foundations, Progress, and Opportunities](https://arxiv.org/abs/2607.11881).
- Meinert et al. (2026), [Continual Reinforcement Learning Is an Integration Problem](https://arxiv.org/abs/2610.41809).
- [An Introduction to Causal Reinforcement Learning](https://arxiv.org/abs/2606.24160).
- Li et al. (2026), [Beyond Final Scores: A Systematic Evaluation of Agents for Long-Horizon AI Research and Development](https://arxiv.org/abs/2608.13417).

## 7. Aussagegrenzen

Alle neuen Scorergebnisse sind deskriptiv. Es wurden keine echten Modellläufe hinzugefügt. Kein Score, keine Aktivierungsänderung und kein Verhaltenstest in diesem Paket belegt subjektives Erleben oder Bewusstsein. Eine externe Reproduktion oder historische Checkpoint-Identität wird hierdurch nicht behauptet.
