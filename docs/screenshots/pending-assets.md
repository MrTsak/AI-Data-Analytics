# Pending screenshot assets

No screenshot assets are pending. The images that showed the application's previous name (the English
overview, the offline launcher composite, the Greek interface in the dark theme) and the social-preview
images were recaptured or replaced after the Phase G1 rename.

The README and gallery screenshots were recaptured from the final application during release preparation,
with the method below. Five of them (`model-comparison-light.png` and gallery images 01–04) came out
identical to the previous captures. The historical CustomTkinter image in `history/` was not recaptured: it
shows the corrected 2026 version of the earlier desktop application, not the current application.

## How the screenshots are made

- The application is served by the offline launcher (`python desktop.py --no-browser`) and captured in
  Chromium at a device scale factor of 2: desktop at 1440 × 900 and phone at 390 × 844.
- Crops come from full-page captures. No application component is hidden or rearranged.
- Predictor images use synthetic input profiles only:
  - the application's default profile;
  - the same profile with HbA1c 6.7% and blood glucose 170 mg/dL.
- Images wider than 1600 pixels are resized to 1600 pixels (Lanczos), and every PNG is optimised
  losslessly. Narrower images are kept at their captured size.
- The offline launcher composite combines the launcher's actual console output, recorded from the run that
  served the page, with a screenshot of the page it served.
