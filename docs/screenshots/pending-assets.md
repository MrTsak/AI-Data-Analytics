# Pending screenshot assets

These approved images show the application's current name. They are recaptured after the Phase G rename
and added then, so that no outdated name is committed as a final asset. Until then, the places they belong
carry an HTML comment pointing here, not a link.

| Image | Destination | Placement | Approved text |
|---|---|---|---|
| Overview, light theme (desktop) | `docs/screenshots/overview-light.png` | README, "Live demonstration and screenshots", first image | Alt text approved in Phase F4 |
| Offline launcher composite | `docs/screenshots/offline-launcher.png` | README, "Run the application offline" | Approved caption: "Composite illustration showing the offline launcher's actual terminal output and the application served locally. Model inference runs entirely in the browser." |
| Greek interface, dark theme (desktop) | `docs/screenshots/gallery/11-greek-interface-dark.png` | `docs/gallery.md`, last image | Approved caption: "The Greek interface in the dark theme." |
| Social previews, English and Greek | `web/og-image.png`, `web/og-image-el.png` | Page metadata (`og:image`, `og:image:alt`) | Approved revised Candidate B and its bilingual alt texts; the current files and metadata stay in place until Phase G |

## How the screenshots are made

- The application is served by the offline launcher (`python desktop.py --no-browser`) and captured in
  Chromium at a device scale factor of 2: desktop at 1440 × 900 and phone at 390 × 844.
- Crops come from full-page captures. No application component is hidden or rearranged.
- Predictor images use synthetic input profiles only:
  - the application's default profile;
  - the same profile with HbA1c 6.7% and blood glucose 170 mg/dL.
- Images wider than 1600 pixels are resized to 1600 pixels (Lanczos), and every PNG is optimised
  losslessly. Narrower images are kept at their captured size.
