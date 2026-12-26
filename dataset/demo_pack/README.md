# SONAR Independent Demonstration Audio Pack

All files below are 6-8 second normalized (16 kHz) WAV tracks built strictly from **held-out test recordings** (zero overlap with training/validation sets), ready to copy to a mobile phone and play toward the Pico 2 W array:

- `01_alarm_emergency.wav`: alarm (Alarm) | source=FSD50K | license=http://creativecommons.org/publicdomain/zero/1.0/ | split=traffic_test
- `02_siren_ambulance.wav`: siren (firetruck) | source=sireNNet | license=CC-BY-4.0 | split=traffic_test
- `03_siren_urbansound.wav`: siren (siren) | source=UrbanSound8K | license=CC-BY-NC-4.0 | split=traffic_test
- `04_hard_neg_car_horn.wav`: background (car_horn) | source=UrbanSound8K | license=CC-BY-NC-4.0 | split=traffic_test
- `05_hard_neg_traffic_engine.wav`: background (Male_speech_and_man_speaking,Idling,Engine_starting,Accelerating_and_revving_and_vroom,Vehicle,Speech,Human_voice,Engine) | source=FSD50K | license=http://creativecommons.org/licenses/by/3.0/ | split=traffic_test
- `06_siren_with_car_horn_0dB.wav`: 0 dB SNR test mixture of `02_siren_ambulance.wav` + `04_hard_neg_car_horn.wav` (both strictly from held-out `traffic_test`).
- `07_fan_normal_id06.wav`: Mode 2 fan `normal` (DCASE2020 MIMII unseen unit `id_06`, test split, CC BY-NC-SA 4.0).
- `08_pump_normal_id06.wav`: Mode 2 pump `normal` (DCASE2020 MIMII unseen unit `id_06`, test split, CC BY-NC-SA 4.0).
