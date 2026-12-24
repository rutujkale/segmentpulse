# Phase 6: Ship

**Status: mostly done** (24 December 2026). The remaining steps need your accounts.

## What this phase includes

Dashboard, tests, README, deployment and demo video.

**Done when:** a stranger can run it from the README.

## Completed

- [x] Dashboard with six pages: Overview, Segment detail, Timeline, Migration, Drift monitor, Evaluation
- [x] Demo set in `data/sample`, so the dashboard opens without running anything
- [x] README with results, limits and the note that the data is synthetic
- [x] Dashboard GIF
- [x] Tests, code checks and a GitHub Actions workflow for Linux and Windows
- [x] `make.bat`, so the same commands work on Windows
- [x] A clean install from the README steps, tested on Linux

## Not done

- [ ] Run on Windows. `make.bat` has not been run on a Windows computer yet.
- [ ] Push to GitHub (you are doing this yourself)
- [ ] Public deployment and live demo link
- [ ] Demo video

## Next steps

1. Follow the Windows steps in the README on your computer.
2. Push to GitHub. The first push also runs the tests on Windows and Linux.
3. Deploy on Streamlit Community Cloud with `dashboard/app.py` as the main file, then add the link to the README.
4. Record a two-minute demo. Week 72 on the Overview page shows an alert during the wedding season.
