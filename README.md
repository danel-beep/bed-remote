# Bed remote

Web Bluetooth remote for Ergomotion / Keeson `KSBT…` adjustable bed controllers (Nordic UART service).
Open the page in Chrome (Android/Mac) or Bluefy (iPhone), tap "+ Подключить мотор", pick `KSBT…`.

Protocol: write `AA 03 00 0A 00 04 01 <key u32 LE> <~signed sum of bytes 5..10> F3 55` to `6e400002-…`.
Keys: head ↑1 ↓2, foot ↑4 ↓8, lumbar ↑64 ↓128, zero-G 4096, relax 8192, TV 16384, anti-snore 32768,
memory 65536, light 131072, flat 134217728. Hold keys repeat every 200 ms; presets run on a single press;
any key (0x10) interrupts a running preset.
